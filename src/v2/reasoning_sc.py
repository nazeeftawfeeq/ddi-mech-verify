"""Reasoning-model judge with self-consistency (GPT-6.1 Sol, k=5) (v2).

Design guarantees:
  - Deterministic zero-cost seeding of `sample_idx = 0` from Phase 2's frozen
    `phase2_checker_cache.jsonl` (`gpt61_sol_holistic`, `prompt_version="b1_h1"`).
  - Append-only JSONL cache (`phase3_reasoning_sc_cache.jsonl`) keyed by
    `sha256(f"gpt61_sol_sc|b1_h1|{claim_id}|{evidence_sha256}|{sample_idx}")[:24]`.
  - Failures and malformed JSON are retried up to 3x and NEVER cached.
  - Hard `--estimate-only` preview guarantees zero OpenAI client instantiation.
  - Pure aggregation rules (`k1`, `sc_majority`, `sc_strict4`, `sc_unanimous`), vote entropy,
    ROC-AUC diagnostic, and strictly drug-disjoint Dev-60 calibration subset selector.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.v2.benchmark import UnifiedBenchmark
from src.v2.checkers import (
    _CORE_METRIC_COLUMNS,
    CheckerCache,
    CheckerTask,
    build_holistic_messages,
    get_checker_spec,
    make_checker_cache_key,
    parse_holistic_response,
)

REASONING_SC_CHECKER_ID = "gpt61_sol_sc"
REASONING_SC_BASE_CHECKER_ID = "gpt61_sol_holistic"
REASONING_SC_MODEL = "openai:gpt-6.1-sol"
REASONING_SC_PROMPT_VERSION = "b1_h1"
REASONING_SC_RULES: tuple[str, ...] = ("k1", "sc_majority", "sc_strict4", "sc_unanimous")
_VALID_UPPER_VERDICTS: frozenset[str] = frozenset({"SUPPORTED", "CONTRADICTED", "INSUFFICIENT"})

REASONING_SC_EVAL_COLUMNS: tuple[str, ...] = (
    "experiment",
    "regime_id",
    "checker_id",
    "model_name",
    "k_samples",
    "consensus_rule",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "delta_cov_vs_k1",
    "delta_cov_ci_low",
    "delta_cov_ci_high",
    "mcnemar_p_vs_k1",
    "delta_prec_vs_k1",
    "delta_prec_ci_low",
    "delta_prec_ci_high",
    "vote_entropy_mean",
    "agreement_rate_mean",
    "entropy_auroc_false_vs_true",
    "p_contra_auroc_false_vs_true",
    "checker_sec_per_claim",
    "parallel_wall_sec_per_claim",
    "cost_usd_per_1k",
)


def make_sc_cache_key(
    claim_id: str,
    evidence_sha256: str,
    sample_idx: int,
    checker_id: str = REASONING_SC_CHECKER_ID,
    prompt_version: str = REASONING_SC_PROMPT_VERSION,
) -> str:
    payload = f"{checker_id}|{prompt_version}|{claim_id}|{evidence_sha256}|{int(sample_idx)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class ReasoningSample:
    """One self-consistency trajectory sample persisted in `phase3_reasoning_sc_cache.jsonl`."""

    cache_key: str
    checker_id: str
    prompt_version: str
    claim_id: str
    evidence_sha256: str
    sample_idx: int
    verdict: str  # "SUPPORTED", "CONTRADICTED", "INSUFFICIENT", or ""
    quote: str = ""
    reasoning: str = ""
    latency_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    timestamp: str = ""
    source: str = "openai_api"
    failed: bool = False

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "checker_id": self.checker_id,
            "prompt_version": self.prompt_version,
            "claim_id": self.claim_id,
            "evidence_sha256": self.evidence_sha256,
            "sample_idx": int(self.sample_idx),
            "verdict": self.verdict,
            "quote": self.quote,
            "reasoning": self.reasoning,
            "latency_sec": float(self.latency_sec),
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "cost_usd": float(self.cost_usd),
            "timestamp": self.timestamp or dt.datetime.now(dt.timezone.utc).isoformat(),
            "source": self.source,
        }

    @classmethod
    def from_cache_dict(cls, rec: dict[str, Any]) -> "ReasoningSample":
        return cls(
            cache_key=str(rec["cache_key"]),
            checker_id=str(rec["checker_id"]),
            prompt_version=str(rec["prompt_version"]),
            claim_id=str(rec["claim_id"]),
            evidence_sha256=str(rec["evidence_sha256"]),
            sample_idx=int(rec["sample_idx"]),
            verdict=str(rec.get("verdict", "")),
            quote=str(rec.get("quote", "")),
            reasoning=str(rec.get("reasoning", "")),
            latency_sec=float(rec.get("latency_sec", 0.0)),
            input_tokens=int(rec.get("input_tokens", 0)),
            output_tokens=int(rec.get("output_tokens", 0)),
            cost_usd=float(rec.get("cost_usd", 0.0)),
            timestamp=str(rec.get("timestamp", "")),
            source=str(rec.get("source", "openai_api")),
            failed=False,
        )


class ReasoningSCCache:
    """Thread-safe append-only JSONL cache for self-consistency samples; failures never cached."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._store: dict[str, ReasoningSample] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    sample = ReasoningSample.from_cache_dict(json.loads(line))
                    self._store[sample.cache_key] = sample

    def get(self, cache_key: str) -> ReasoningSample | None:
        with self._lock:
            return self._store.get(cache_key)

    def put(self, sample: ReasoningSample) -> None:
        if sample.failed:
            return
        with self._lock:
            self._store[sample.cache_key] = sample
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(sample.to_cache_dict(), ensure_ascii=False) + "\n")
                fh.flush()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


def seed_sample_zero_from_phase2_cache(
    sc_cache: ReasoningSCCache,
    phase2_cache: CheckerCache | None,
    tasks: Sequence[CheckerTask],
    *,
    persist: bool = True,
) -> int:
    """Seed `sample_idx=0` directly from Phase 2 `gpt61_sol_holistic` cache (`0` API calls)."""
    if phase2_cache is None:
        return 0
    base_spec = get_checker_spec(REASONING_SC_BASE_CHECKER_ID)
    seeded = 0
    seen_keys: set[str] = set()
    for task in tasks:
        if not task.sentences:
            continue
        sha = task.resolved_sha256()
        sc_key = make_sc_cache_key(task.claim_id, sha, 0)
        if sc_key in seen_keys or sc_cache.get(sc_key) is not None:
            continue
        seen_keys.add(sc_key)
        p2_key = make_checker_cache_key(
            base_spec.checker_id, base_spec.prompt_version, task.claim_id, sha
        )
        hit = phase2_cache.get(p2_key)
        if hit is None or hit.failed or hit.verdict not in _VALID_UPPER_VERDICTS:
            continue
        sample = ReasoningSample(
            cache_key=sc_key,
            checker_id=REASONING_SC_CHECKER_ID,
            prompt_version=REASONING_SC_PROMPT_VERSION,
            claim_id=task.claim_id,
            evidence_sha256=sha,
            sample_idx=0,
            verdict=hit.verdict,
            quote=hit.quote,
            reasoning=hit.reasoning,
            latency_sec=hit.latency_sec,
            input_tokens=hit.input_tokens,
            output_tokens=hit.output_tokens,
            cost_usd=hit.cost_usd,
            timestamp=hit.timestamp,
            source="phase2_cache",
            failed=False,
        )
        if persist:
            sc_cache.put(sample)
        seeded += 1
    return seeded


def estimate_reasoning_sc_cost(
    tasks_with_k: Sequence[tuple[CheckerTask, int]],
    sc_cache: ReasoningSCCache,
    phase2_cache: CheckerCache | None = None,
) -> dict[str, Any]:
    """Compute exact cache-deduplicated call count and USD cost with ZERO OpenAI API calls."""
    base_spec = get_checker_spec(REASONING_SC_BASE_CHECKER_ID)
    n_empty = 0
    n_s0_phase2_hits = 0
    n_sc_cache_hits = 0
    unique_misses: dict[str, tuple[CheckerTask, int]] = {}
    seen_p2_s0: set[str] = set()

    for task, k in tasks_with_k:
        if not task.sentences:
            n_empty += 1
            continue
        sha = task.resolved_sha256()
        for s in range(int(k)):
            sc_key = make_sc_cache_key(task.claim_id, sha, s)
            if sc_cache.get(sc_key) is not None:
                n_sc_cache_hits += 1
                continue
            if s == 0 and phase2_cache is not None:
                p2_key = make_checker_cache_key(
                    base_spec.checker_id, base_spec.prompt_version, task.claim_id, sha
                )
                hit = phase2_cache.get(p2_key)
                if hit is not None and not hit.failed and hit.verdict in _VALID_UPPER_VERDICTS:
                    if sc_key not in seen_p2_s0:
                        seen_p2_s0.add(sc_key)
                        n_s0_phase2_hits += 1
                    continue
            unique_misses.setdefault(sc_key, (task, s))

    est_in_tokens = 0
    for task, _ in unique_misses.values():
        msgs = build_holistic_messages(task.claim_text, task.sentences)
        est_in_tokens += max(1, len(json.dumps(msgs, ensure_ascii=False)) // 4)
    # Phase 2 empirical mean output tokens for gpt-6.1-sol is ~87-101; use spec.est_out_tokens (101).
    est_out_tokens = len(unique_misses) * base_spec.est_out_tokens
    est_cost_usd = (
        est_in_tokens * base_spec.price_in_per_1m + est_out_tokens * base_spec.price_out_per_1m
    ) / 1_000_000.0

    return {
        "checker_id": REASONING_SC_CHECKER_ID,
        "model_name": REASONING_SC_MODEL,
        "n_task_entries": len(tasks_with_k),
        "n_empty_packs": n_empty,
        "n_sc_cache_hits": n_sc_cache_hits,
        "n_phase2_s0_reused": n_s0_phase2_hits,
        "n_unique_api_calls": len(unique_misses),
        "est_input_tokens": int(est_in_tokens),
        "est_output_tokens": int(est_out_tokens),
        "est_cost_usd": float(est_cost_usd),
    }


def _call_gpt61_sol_sample_once(
    task: CheckerTask,
    sample_idx: int,
    client: Any,
) -> ReasoningSample:
    """Execute one GPT-6.1 Sol call (no `temperature` arg); returns `failed=True` on error."""
    base_spec = get_checker_spec(REASONING_SC_BASE_CHECKER_ID)
    model_id = (
        base_spec.model_name.partition(":")[2]
        if ":" in base_spec.model_name
        else base_spec.model_name
    )
    sha = task.resolved_sha256()
    sc_key = make_sc_cache_key(task.claim_id, sha, sample_idx)
    msgs = build_holistic_messages(task.claim_text, task.sentences)

    last_err = ""
    for attempt in range(5):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=model_id,
                messages=msgs,
                max_completion_tokens=6000,
                reasoning_effort="medium",
            )
            lat = time.perf_counter() - t0
            raw_text = (resp.choices[0].message.content or "").strip()
            parsed = parse_holistic_response(raw_text)
            if parsed is None:
                last_err = f"malformed_json: {raw_text[:120]}"
                if attempt < 4:
                    time.sleep(min(15.0, 1.5 * (attempt + 1)))
                    continue
                break
            verdict, quote, reasoning = parsed
            usage = getattr(resp, "usage", None)
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            cost = (
                in_tok * base_spec.price_in_per_1m + out_tok * base_spec.price_out_per_1m
            ) / 1_000_000.0
            return ReasoningSample(
                cache_key=sc_key,
                checker_id=REASONING_SC_CHECKER_ID,
                prompt_version=REASONING_SC_PROMPT_VERSION,
                claim_id=task.claim_id,
                evidence_sha256=sha,
                sample_idx=sample_idx,
                verdict=verdict,
                quote=quote,
                reasoning=reasoning,
                latency_sec=lat,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=float(cost),
                timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
                source="openai_api",
                failed=False,
            )
        except Exception as exc:
            last_err = str(exc)[:200]
            if attempt < 4:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue

    return ReasoningSample(
        cache_key=sc_key,
        checker_id=REASONING_SC_CHECKER_ID,
        prompt_version=REASONING_SC_PROMPT_VERSION,
        claim_id=task.claim_id,
        evidence_sha256=sha,
        sample_idx=sample_idx,
        verdict="",
        reasoning=f"api_error: {last_err}",
        latency_sec=0.0,
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
        source="openai_api",
        failed=True,
    )


def run_reasoning_sc_tasks(
    tasks_with_k: Sequence[tuple[CheckerTask, int]],
    sc_cache: ReasoningSCCache,
    phase2_cache: CheckerCache | None = None,
    *,
    estimate_only: bool = False,
    max_workers: int = 6,
    custom_caller: Callable[[CheckerTask, int], ReasoningSample] | None = None,
) -> tuple[list[list[ReasoningSample]], dict[str, Any]]:
    """Run or estimate `k`-sample self-consistency for a sequence of `(CheckerTask, k)` items.

    When `estimate_only=True`, makes ZERO OpenAI API calls (never instantiates OpenAI client)
    and returns `([], estimate_dict)`.
    """
    est = estimate_reasoning_sc_cost(tasks_with_k, sc_cache, phase2_cache=phase2_cache)
    if estimate_only:
        return [], est

    # Persist any available Phase 2 s=0 hits into sc_cache before dispatching missing samples.
    seed_sample_zero_from_phase2_cache(
        sc_cache, phase2_cache, [t for t, _ in tasks_with_k], persist=True
    )

    unique_misses: dict[str, tuple[CheckerTask, int]] = {}
    for task, k in tasks_with_k:
        if not task.sentences:
            continue
        sha = task.resolved_sha256()
        for s in range(int(k)):
            sc_key = make_sc_cache_key(task.claim_id, sha, s)
            if sc_cache.get(sc_key) is None and sc_key not in unique_misses:
                unique_misses[sc_key] = (task, s)

    failed_by_key: dict[str, ReasoningSample] = {}
    miss_items = list(unique_misses.items())

    if miss_items:
        if custom_caller is not None:
            for sc_key, (task, s) in miss_items:
                sample = custom_caller(task, s)
                if sample.failed:
                    failed_by_key[sc_key] = sample
                else:
                    sc_cache.put(sample)
        else:
            from dotenv import load_dotenv
            from openai import OpenAI

            load_dotenv()
            client = OpenAI()
            completed = 0
            running_cost = 0.0
            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                futures = {
                    pool.submit(_call_gpt61_sol_sample_once, task, s, client): sc_key
                    for sc_key, (task, s) in miss_items
                }
                for fut in as_completed(futures):
                    sc_key = futures[fut]
                    sample = fut.result()
                    if sample.failed:
                        failed_by_key[sc_key] = sample
                    else:
                        sc_cache.put(sample)
                    completed += 1
                    running_cost += sample.cost_usd
                    if completed % 50 == 0 or completed == len(miss_items):
                        print(
                            f"  [gpt61_sol_sc] {completed}/{len(miss_items)} "
                            f"(cum_cost=${running_cost:.3f})",
                            flush=True,
                        )

    aligned: list[list[ReasoningSample]] = []
    for task, k in tasks_with_k:
        if not task.sentences:
            aligned.append([])
            continue
        sha = task.resolved_sha256()
        samples_for_task: list[ReasoningSample] = []
        for s in range(int(k)):
            sc_key = make_sc_cache_key(task.claim_id, sha, s)
            hit = sc_cache.get(sc_key)
            if hit is not None:
                samples_for_task.append(hit)
            elif sc_key in failed_by_key:
                samples_for_task.append(failed_by_key[sc_key])
            else:
                samples_for_task.append(
                    ReasoningSample(
                        cache_key=sc_key,
                        checker_id=REASONING_SC_CHECKER_ID,
                        prompt_version=REASONING_SC_PROMPT_VERSION,
                        claim_id=task.claim_id,
                        evidence_sha256=sha,
                        sample_idx=s,
                        verdict="",
                        reasoning="missing_sample",
                        failed=True,
                    )
                )
        aligned.append(samples_for_task)
    return aligned, est


# ---------------------------------------------------------------------------
# Pure Consensus Aggregation, Vote Entropy, AUROC & Dev-60 Selector (§6.2–6.3)
# ---------------------------------------------------------------------------


def aggregate_sc_votes(verdicts: Sequence[str], rule: str) -> str:
    """Aggregate `k` discrete 3-class verdicts under `k1|sc_majority|sc_strict4|sc_unanimous`."""
    if rule not in REASONING_SC_RULES:
        raise ValueError(f"Unknown consensus rule: {rule!r} (expected one of {REASONING_SC_RULES})")
    clean = [str(v).strip().upper() for v in verdicts if str(v).strip().upper() in _VALID_UPPER_VERDICTS]
    if not clean:
        return "INSUFFICIENT"
    if rule == "k1":
        return clean[0]

    k = len(clean)
    n_sup = sum(1 for v in clean if v == "SUPPORTED")
    n_con = sum(1 for v in clean if v == "CONTRADICTED")

    if rule == "sc_majority":
        thresh = (k // 2) + 1  # 3 for k=5; ties (2-2-1, 2-1-2) -> INSUFFICIENT
        if n_sup >= thresh:
            return "SUPPORTED"
        if n_con >= thresh:
            return "CONTRADICTED"
        return "INSUFFICIENT"
    if rule == "sc_strict4":
        thresh = min(4, k)
        if n_sup >= thresh:
            return "SUPPORTED"
        if n_con >= thresh:
            return "CONTRADICTED"
        return "INSUFFICIENT"
    # sc_unanimous
    if n_sup == k:
        return "SUPPORTED"
    if n_con == k:
        return "CONTRADICTED"
    return "INSUFFICIENT"


def compute_vote_diagnostics(verdicts: Sequence[str]) -> dict[str, float]:
    """Compute agreement rate, Shannon vote entropy (bits), and per-class vote shares."""
    clean = [str(v).strip().upper() for v in verdicts if str(v).strip().upper() in _VALID_UPPER_VERDICTS]
    if not clean:
        return {
            "agreement_rate": 1.0,
            "vote_entropy": 0.0,
            "p_support_votes": 0.0,
            "p_contra_votes": 0.0,
            "p_insuff_votes": 1.0,
        }
    k = float(len(clean))
    n_sup = sum(1 for v in clean if v == "SUPPORTED")
    n_con = sum(1 for v in clean if v == "CONTRADICTED")
    n_ins = sum(1 for v in clean if v == "INSUFFICIENT")
    probs = [n_sup / k, n_con / k, n_ins / k]
    entropy = -sum(p * math.log2(p) for p in probs if p > 0.0)
    return {
        "agreement_rate": float(max(n_sup, n_con, n_ins) / k),
        "vote_entropy": float(entropy),
        "p_support_votes": float(n_sup / k),
        "p_contra_votes": float(n_con / k),
        "p_insuff_votes": float(n_ins / k),
    }


def compute_binary_auroc(
    y_true_binary: Sequence[int | bool],
    scores: Sequence[float],
) -> float | None:
    """Exact rank-based (Mann-Whitney U) ROC-AUC with average tie handling; returns None if degenerate."""
    y = np.asarray(y_true_binary, dtype=int)
    s = np.asarray(scores, dtype=float)
    valid = ~np.isnan(s)
    y = y[valid]
    s = s[valid]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(ranks[y == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def _stratified_sample_indices(
    df: pd.DataFrame,
    n_select: int,
    rng: np.random.Generator,
) -> list[int]:
    """Deterministically sample `n_select` row indices balanced across `claim_type`."""
    if n_select <= 0 or df.empty:
        return []
    if len(df) <= n_select:
        return list(df.index)

    by_type: dict[str, list[int]] = {}
    for ctype in sorted(df["claim_type"].astype(str).unique()):
        idxs = list(df[df["claim_type"].astype(str) == ctype].index)
        perm = rng.permutation(idxs).tolist()
        by_type[ctype] = perm

    chosen: list[int] = []
    ctypes = sorted(by_type.keys())
    cursor = {ct: 0 for ct in ctypes}
    while len(chosen) < n_select:
        progressed = False
        for ct in ctypes:
            if len(chosen) >= n_select:
                break
            if cursor[ct] < len(by_type[ct]):
                chosen.append(by_type[ct][cursor[ct]])
                cursor[ct] += 1
                progressed = True
        if not progressed:
            break
    return chosen


def select_dev_calibration_subset(
    bench: UnifiedBenchmark,
    n_target: int = 60,
    seed: int = 42,
) -> pd.DataFrame:
    """Select strictly drug-disjoint Dev calibration subset (`32` FALSE + `20` TRUE + `8` Other)."""
    dev = bench.dev.copy()
    false_df = dev[dev["label"] == "FALSE"]
    true_df = dev[dev["label"] == "TRUE"]
    other_df = dev[dev["label"].isin(["UNCERTAIN", "NOT_CHECKABLE"])]

    rng = np.random.default_rng(seed)
    rem = max(0, int(n_target) - len(false_df))
    n_true_target = min(len(true_df), 20 if n_target == 60 else int(round(rem * (20.0 / 28.0))))
    n_other_target = min(len(other_df), rem - n_true_target)

    true_idx = _stratified_sample_indices(true_df, n_true_target, rng)
    other_idx = _stratified_sample_indices(other_df, n_other_target, rng)
    selected = pd.concat([false_df, dev.loc[true_idx], dev.loc[other_idx]], ignore_index=False)
    selected = selected.sort_index().reset_index(drop=True)

    # Hard anti-leakage guard: verify zero Test drugs in calibration subset.
    sel_drugs = set(selected["drug_a_id"].dropna()) | set(selected["drug_b_id"].dropna())
    bench.assert_no_test_drug_leakage(sel_drugs)
    return selected
