"""Offline unit tests for GPT-6.1 Sol Self-Consistency (6 tests, $0, zero API calls)."""

from __future__ import annotations

import builtins
import math
from pathlib import Path
from typing import Any

import pytest

from src.v2.benchmark import load_benchmark
from src.v2.checkers import (
    CheckerCache,
    CheckerResult,
    CheckerTask,
    get_checker_spec,
    make_checker_cache_key,
)
from src.v2.reasoning_sc import (
    REASONING_SC_BASE_CHECKER_ID,
    REASONING_SC_CHECKER_ID,
    REASONING_SC_PROMPT_VERSION,
    ReasoningSample,
    ReasoningSCCache,
    aggregate_sc_votes,
    compute_binary_auroc,
    compute_vote_diagnostics,
    estimate_reasoning_sc_cost,
    make_sc_cache_key,
    run_reasoning_sc_tasks,
    select_dev_calibration_subset,
)


def test_reasoning_sc_reuses_phase2_k1_as_sample_zero(tmp_path: Path) -> None:
    """1. Verifies s=0 hits phase2_checker_cache.jsonl and --estimate-only bills only k-1=4 calls/pack."""
    p2_cache = CheckerCache(tmp_path / "p2.jsonl")
    sc_cache = ReasoningSCCache(tmp_path / "sc.jsonl")

    base_spec = get_checker_spec(REASONING_SC_BASE_CHECKER_ID)
    task = CheckerTask(claim_id="C100", claim_text="Drug A inhibits CYP3A4.", sentences=("Drug A inhibits CYP3A4.",))
    sha = task.resolved_sha256()
    p2_key = make_checker_cache_key(base_spec.checker_id, base_spec.prompt_version, task.claim_id, sha)
    p2_cache.put(
        CheckerResult(
            cache_key=p2_key,
            checker_id=base_spec.checker_id,
            prompt_version=base_spec.prompt_version,
            claim_id=task.claim_id,
            evidence_sha256=sha,
            raw_prob=None,
            verdict="SUPPORTED",
            quote="Drug A inhibits CYP3A4.",
            reasoning="Directly stated.",
            latency_sec=3.2,
            input_tokens=450,
            output_tokens=80,
            cost_usd=0.0017,
        )
    )

    est = estimate_reasoning_sc_cost([(task, 5)], sc_cache, phase2_cache=p2_cache)
    assert est["n_phase2_s0_reused"] == 1
    assert est["n_unique_api_calls"] == 4

    # Running with custom_caller must only invoke caller for s in {1, 2, 3, 4}.
    called_indices: list[int] = []

    def _caller(t: CheckerTask, s: int) -> ReasoningSample:
        called_indices.append(s)
        return ReasoningSample(
            cache_key=make_sc_cache_key(t.claim_id, t.resolved_sha256(), s),
            checker_id=REASONING_SC_CHECKER_ID,
            prompt_version=REASONING_SC_PROMPT_VERSION,
            claim_id=t.claim_id,
            evidence_sha256=t.resolved_sha256(),
            sample_idx=s,
            verdict="SUPPORTED",
            latency_sec=3.0,
            cost_usd=0.0018,
        )

    aligned, _ = run_reasoning_sc_tasks(
        [(task, 5)], sc_cache, phase2_cache=p2_cache, custom_caller=_caller
    )
    assert sorted(called_indices) == [1, 2, 3, 4]
    assert len(aligned[0]) == 5
    assert aligned[0][0].source == "phase2_cache"


def test_reasoning_sc_aggregation_rules() -> None:
    """2. Exhaustively tests k1, sc_majority (>=3/5), sc_strict4 (>=4/5), sc_unanimous (5/5), and ties."""
    v_5_sup = ["SUPPORTED"] * 5
    assert aggregate_sc_votes(v_5_sup, "k1") == "SUPPORTED"
    assert aggregate_sc_votes(v_5_sup, "sc_majority") == "SUPPORTED"
    assert aggregate_sc_votes(v_5_sup, "sc_strict4") == "SUPPORTED"
    assert aggregate_sc_votes(v_5_sup, "sc_unanimous") == "SUPPORTED"

    v_4_con = ["INSUFFICIENT", "CONTRADICTED", "CONTRADICTED", "CONTRADICTED", "CONTRADICTED"]
    assert aggregate_sc_votes(v_4_con, "k1") == "INSUFFICIENT"
    assert aggregate_sc_votes(v_4_con, "sc_majority") == "CONTRADICTED"
    assert aggregate_sc_votes(v_4_con, "sc_strict4") == "CONTRADICTED"
    assert aggregate_sc_votes(v_4_con, "sc_unanimous") == "INSUFFICIENT"

    v_3_sup = ["SUPPORTED", "SUPPORTED", "SUPPORTED", "INSUFFICIENT", "CONTRADICTED"]
    assert aggregate_sc_votes(v_3_sup, "sc_majority") == "SUPPORTED"
    assert aggregate_sc_votes(v_3_sup, "sc_strict4") == "INSUFFICIENT"
    assert aggregate_sc_votes(v_3_sup, "sc_unanimous") == "INSUFFICIENT"

    # Ties: 2-2-1 and 2-1-2 must resolve to INSUFFICIENT under all consensus rules.
    for tie in (
        ["SUPPORTED", "SUPPORTED", "CONTRADICTED", "CONTRADICTED", "INSUFFICIENT"],
        ["SUPPORTED", "SUPPORTED", "INSUFFICIENT", "INSUFFICIENT", "CONTRADICTED"],
    ):
        assert aggregate_sc_votes(tie, "sc_majority") == "INSUFFICIENT"
        assert aggregate_sc_votes(tie, "sc_strict4") == "INSUFFICIENT"
        assert aggregate_sc_votes(tie, "sc_unanimous") == "INSUFFICIENT"


def test_reasoning_sc_vote_entropy_and_auroc() -> None:
    """3. Verifies H=0.0 for 5/5, max entropy for split votes, and exact AUROC computation."""
    d_unim = compute_vote_diagnostics(["SUPPORTED"] * 5)
    assert d_unim["agreement_rate"] == pytest.approx(1.0)
    assert d_unim["vote_entropy"] == pytest.approx(0.0)
    assert d_unim["p_support_votes"] == pytest.approx(1.0)
    assert d_unim["p_contra_votes"] == pytest.approx(0.0)

    d_split = compute_vote_diagnostics(
        ["SUPPORTED", "SUPPORTED", "CONTRADICTED", "CONTRADICTED", "INSUFFICIENT"]
    )
    expected_h = -(2 * (0.4 * math.log2(0.4)) + 0.2 * math.log2(0.2))
    assert d_split["agreement_rate"] == pytest.approx(0.4)
    assert d_split["vote_entropy"] == pytest.approx(expected_h, abs=1e-6)

    # Perfect separation -> AUROC = 1.0; inverted -> 0.0; tied -> 0.5
    assert compute_binary_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_binary_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert compute_binary_auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert compute_binary_auroc([1, 1], [0.2, 0.8]) is None


def test_reasoning_sc_dev_stratified60_no_test_leakage() -> None:
    """4. Verifies select_dev_calibration_subset includes all 32 Dev FALSE, len==60, zero Test overlap."""
    bench = load_benchmark()
    cal_df = select_dev_calibration_subset(bench, n_target=60, seed=42)
    assert len(cal_df) == 60
    assert int((cal_df["label"] == "FALSE").sum()) == 32
    assert int((cal_df["label"] == "TRUE").sum()) == 20
    assert int(cal_df["label"].isin(["UNCERTAIN", "NOT_CHECKABLE"]).sum()) == 8
    assert set(cal_df["super_split"]) == {"dev"}
    drugs = set(cal_df["drug_a_id"].dropna()) | set(cal_df["drug_b_id"].dropna())
    bench.assert_no_test_drug_leakage(drugs)


def test_reasoning_sc_never_caches_failures(tmp_path: Path) -> None:
    """5. Failed API call is not written to phase3_reasoning_sc_cache.jsonl and stays flagged."""
    sc_cache = ReasoningSCCache(tmp_path / "sc.jsonl")
    task = CheckerTask(claim_id="C_FAIL", claim_text="Drug X blocks Y.", sentences=("Evidence.",))

    def _failing_caller(t: CheckerTask, s: int) -> ReasoningSample:
        return ReasoningSample(
            cache_key=make_sc_cache_key(t.claim_id, t.resolved_sha256(), s),
            checker_id=REASONING_SC_CHECKER_ID,
            prompt_version=REASONING_SC_PROMPT_VERSION,
            claim_id=t.claim_id,
            evidence_sha256=t.resolved_sha256(),
            sample_idx=s,
            verdict="" if s == 2 else "SUPPORTED",
            failed=(s == 2),
        )

    aligned, _ = run_reasoning_sc_tasks([(task, 5)], sc_cache, custom_caller=_failing_caller)
    assert len(sc_cache) == 4  # s=2 failure was NOT cached
    assert aligned[0][2].failed is True
    assert sum(1 for x in aligned[0] if not x.failed) == 4


def test_reasoning_sc_estimate_only_zero_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """6. Guarantees zero OpenAI client instantiation when estimate_only=True."""
    real_import = builtins.__import__

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "openai" or name.startswith("openai."):
            raise AssertionError("openai module must NEVER be imported when estimate_only=True")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    sc_cache = ReasoningSCCache(tmp_path / "sc.jsonl")
    task = CheckerTask(claim_id="C_EST", claim_text="Drug A induces CYP3A4.", sentences=("Evidence sentence.",))
    results, est = run_reasoning_sc_tasks([(task, 5)], sc_cache, estimate_only=True)
    assert results == []
    assert est["n_unique_api_calls"] == 5
    assert est["est_cost_usd"] > 0.0
