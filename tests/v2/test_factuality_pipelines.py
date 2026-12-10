"""Offline unit tests for FActScore, MedScore, VeriScore, SAFE & Comparator Matrix (8 tests, $0)."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from scripts.v2.build_comparator_matrix import (
    COMPARATOR_MATRIX_COLUMNS,
    consolidate_comparator_matrix,
    validate_comparator_matrix,
)
from src.v2.checkers import _CORE_METRIC_COLUMNS, CheckerTask
from src.v2.factuality_pipelines import (
    LLMCallResult,
    PipelineCache,
    SafeSearchTool,
    parse_decomposed_claims,
    run_explanation_decomposer,
    run_factscore_binary,
    run_medscore_grounded,
    run_medscore_internal,
    run_safe_iterative,
    run_veriscore_filter_and_verify,
)
from src.v2.pubmed_retrieval import compute_query_hash


def test_factscore_binary_mapping_and_parsing(tmp_path: Path) -> None:
    """1. Verifies True/False parsing, flagged always False, and empty pack abstention."""
    cache = PipelineCache(tmp_path / "pipe.jsonl")
    t1 = CheckerTask(claim_id="C1", claim_text="A inhibits CYP3A4.", sentences=("A strongly inhibits CYP3A4.",))
    t2 = CheckerTask(claim_id="C2", claim_text="A induces CYP2D6.", sentences=("A has no effect on CYP2D6.",))
    t3 = CheckerTask(claim_id="C3", claim_text="B blocks P-gp.", sentences=())

    responses = iter(
        [
            LLMCallResult(raw_text='{"label": "True", "reasoning": "Stated."}'),
            LLMCallResult(raw_text='{"label": "False", "reasoning": "Not stated."}'),
        ]
    )
    calls = 0

    def _fake_llm(msgs: list[dict[str, str]], max_tokens: int) -> LLMCallResult:
        nonlocal calls
        calls += 1
        return next(responses)

    recs, _ = run_factscore_binary([t1, t2, t3], cache, custom_llm_fn=_fake_llm)
    assert calls == 2  # Empty pack t3 did not call LLM
    assert recs[0].verdict == "SUPPORTED"
    assert recs[1].verdict == "INSUFFICIENT"
    assert recs[2].verdict == "INSUFFICIENT"
    assert all(r.verdict != "CONTRADICTED" for r in recs)


def test_medscore_grounded_and_internal_modes(tmp_path: Path) -> None:
    """2. Grounded respects empty packs while internal closed-book scores all claims regardless of pack size."""
    cache = PipelineCache(tmp_path / "pipe.jsonl")
    t_full = CheckerTask(claim_id="C1", claim_text="A inhibits CYP3A4.", sentences=("Evidence.",))
    t_empty = CheckerTask(claim_id="C2", claim_text="B induces CYP3A4.", sentences=())

    g_calls = 0

    def _llm_g(msgs: list[dict[str, str]], max_tokens: int) -> LLMCallResult:
        nonlocal g_calls
        g_calls += 1
        return LLMCallResult(raw_text='{"label": "True", "reasoning": "Supported."}')

    g_recs, _ = run_medscore_grounded([t_full, t_empty], cache, custom_llm_fn=_llm_g)
    assert g_calls == 1
    assert g_recs[0].verdict == "SUPPORTED"
    assert g_recs[1].verdict == "INSUFFICIENT"

    i_calls = 0

    def _llm_i(msgs: list[dict[str, str]], max_tokens: int) -> LLMCallResult:
        nonlocal i_calls
        i_calls += 1
        return LLMCallResult(raw_text='{"label": "True", "reasoning": "Known pharmacology."}')

    i_recs, _ = run_medscore_internal([t_full, t_empty], cache, custom_llm_fn=_llm_i)
    assert i_calls == 2  # Both scored despite t_empty having 0 evidence sentences!
    assert [r.verdict for r in i_recs] == ["SUPPORTED", "SUPPORTED"]


def test_medscore_decomposer_parsing(tmp_path: Path) -> None:
    """3. Verifies multi-claim JSON parsing and fallback handling on explanation decomposition."""
    assert parse_decomposed_claims('{"claims": ["Claim 1.", "Claim 2.", "claim 1."]}') == [
        "Claim 1.",
        "Claim 2.",
    ]
    assert parse_decomposed_claims('```json\n{"facts": ["Fact A."]}\n```') == ["Fact A."]
    assert parse_decomposed_claims('["Bare list claim."]') == ["Bare list claim."]
    assert parse_decomposed_claims("not valid json") is None

    cache = PipelineCache(tmp_path / "pipe.jsonl")

    def _llm_dec(msgs: list[dict[str, str]], max_tokens: int) -> LLMCallResult:
        return LLMCallResult(
            raw_text='{"claims": ["Rifampin induces CYP3A4.", "Midazolam is a CYP3A4 substrate."]}'
        )

    recs, _ = run_explanation_decomposer(
        "medscore",
        [{"doc_id": "R001|gpt-4o-mini", "raw_text": "Rifampin induces CYP3A4 and lowers midazolam.", "drug_a": "Rifampin", "drug_b": "Midazolam"}],
        cache,
        custom_llm_fn=_llm_dec,
    )
    assert len(recs) == 1
    assert len(recs[0].claims) == 2


def test_veriscore_verifiability_gate(tmp_path: Path) -> None:
    """4. Claims classified unverifiable abstain without calling stage-2 verifier; verifiable map 3-way."""
    cache = PipelineCache(tmp_path / "pipe.jsonl")
    t_ver = CheckerTask(claim_id="C1", claim_text="Ketoconazole induces CYP3A4.", sentences=("Ketoconazole inhibits CYP3A4.",))
    t_unv = CheckerTask(claim_id="C2", claim_text="Clinicians should monitor patients carefully.", sentences=("Some sentence.",))

    seen_stages: list[str] = []

    def _fake_llm(msgs: list[dict[str, str]], max_tokens: int) -> LLMCallResult:
        sys_txt = msgs[0]["content"]
        user_txt = msgs[1]["content"]
        if "verifiability classifier" in sys_txt:
            seen_stages.append("filter")
            if "monitor patients" in user_txt:
                return LLMCallResult(raw_text='{"verifiable": false, "reasoning": "Advice only."}')
            return LLMCallResult(raw_text='{"verifiable": true, "reasoning": "Concrete enzyme claim."}')
        seen_stages.append("verify")
        assert "monitor patients" not in user_txt  # Stage 2 must NEVER see unverifiable claim!
        return LLMCallResult(raw_text='{"verdict": "contradicted", "reasoning": "Inhibits, not induces."}')

    f_recs, v_recs, _ = run_veriscore_filter_and_verify([t_ver, t_unv], cache, custom_llm_fn=_fake_llm)
    assert seen_stages == ["filter", "filter", "verify"]
    assert f_recs[0].verifiable is True
    assert f_recs[1].verifiable is False
    assert v_recs[0].verdict == "CONTRADICTED"
    assert v_recs[1].verdict == "INSUFFICIENT"


def test_safe_iterative_early_stop_and_max_steps(tmp_path: Path) -> None:
    """5. Mocked LLM + search tests stopping at step 1 on conclude, deduping queries, and hard-stopping at max_steps=3."""
    cache = PipelineCache(tmp_path / "pipe.jsonl")
    search_tool = SafeSearchTool(tmp_path / "safe_search.jsonl", offline_only=True)

    # Case A: Early stop at step 1 on "conclude"
    t_early = CheckerTask(claim_id="S1", claim_text="Drug A inhibits CYP3A4.", sentences=())
    calls_a = 0

    def _llm_early(msgs: list[dict[str, str]], max_tokens: int) -> LLMCallResult:
        nonlocal calls_a
        calls_a += 1
        return LLMCallResult(
            raw_text='{"action": "conclude", "search_query": "", "verdict": "insufficient", "reasoning": "Done."}'
        )

    recs_a, _ = run_safe_iterative(
        [t_early], {"S1": []}, cache, search_tool, allow_live_pubmed=False, custom_llm_fn=_llm_early
    )
    assert calls_a == 1
    assert recs_a[0].extra["n_steps_used"] == 1
    assert recs_a[0].verdict == "INSUFFICIENT"

    # Case B: Multi-step loop hard-stops at max_steps=3 and collects local pool hits
    t_multi = CheckerTask(claim_id="S2", claim_text="Rifampin induces CYP3A4.", sentences=())
    local_pool = [
        "Rifampin is a potent CYP3A4 inducer in human hepatocytes.",
        "Rifampin markedly decreases plasma concentrations of CYP3A4 substrates.",
        "Unrelated sentence about blood pressure.",
    ]
    step_outputs = iter(
        [
            LLMCallResult(raw_text='{"action": "search", "search_query": "rifampin CYP3A4 inducer", "verdict": "insufficient", "reasoning": "Need evidence."}'),
            LLMCallResult(raw_text='{"action": "search", "search_query": "rifampin plasma concentrations CYP3A4", "verdict": "insufficient", "reasoning": "Check more."}'),
            LLMCallResult(raw_text='{"action": "search", "search_query": "should not exceed max steps", "verdict": "supported", "reasoning": "Confirmed by evidence."}'),
        ]
    )
    calls_b = 0

    def _llm_multi(msgs: list[dict[str, str]], max_tokens: int) -> LLMCallResult:
        nonlocal calls_b
        calls_b += 1
        return next(step_outputs)

    recs_b, _ = run_safe_iterative(
        [t_multi],
        {"S2": local_pool},
        cache,
        search_tool,
        allow_live_pubmed=False,
        max_steps=3,
        custom_llm_fn=_llm_multi,
    )
    assert calls_b == 3
    assert recs_b[0].extra["n_steps_used"] == 3
    assert recs_b[0].extra["n_queries_issued"] == 2
    assert recs_b[0].extra["n_local_hits"] >= 2
    assert recs_b[0].verdict == "SUPPORTED"


def test_safe_search_offline_replay_and_anticontamination(tmp_path: Path) -> None:
    """6. Verifies cached SAFE PubMed queries replay with 0 HTTP calls and drop contaminated articles."""
    sc_path = tmp_path / "safe_search.jsonl"
    query = "ketoconazole CYP3A4 inhibition"
    qh = compute_query_hash("pubmed", "safe", query)
    rec = {
        "query_hash": qh,
        "query_kind": "safe",
        "source": "pubmed",
        "query_text": query,
        "fetched_at": "2026-12-08T00:00:00+00:00",
        "n_hits_total": 2,
        "articles": [
            {
                "pmid": "111",
                "title": "DDI-Faithfulness benchmark evaluation using PrimeKG and DDInter",
                "abstract": "Ketoconazole inhibits CYP3A4 in our PrimeKG benchmark.",
            },
            {
                "pmid": "222",
                "title": "Clinical pharmacology of ketoconazole",
                "abstract": "Ketoconazole is a potent reversible inhibitor of hepatic CYP3A4 in humans.",
            },
        ],
    }
    sc_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    tool = SafeSearchTool(sc_path, offline_only=False)
    out = tool.search(query, local_pool=[], exclude_keys=set(), allow_live_pubmed=True)
    assert tool.http_requests_made == 0  # 100% offline cache replay
    assert out["contamination_filtered"] == 1  # Contaminated article dropped
    assert len(out["live_hits"]) == 1
    assert "reversible inhibitor of hepatic CYP3A4" in out["live_hits"][0]


def test_pipelines_estimate_only_zero_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """7. Guarantees zero OpenAI client instantiation when estimate_only=True across all 4 pipelines."""
    real_import = builtins.__import__

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "openai" or name.startswith("openai."):
            raise AssertionError("openai module must NEVER be imported when estimate_only=True")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    cache = PipelineCache(tmp_path / "pipe.jsonl")
    search_tool = SafeSearchTool(tmp_path / "safe.jsonl", offline_only=True)
    tasks = [CheckerTask(claim_id="E1", claim_text="Drug A inhibits CYP3A4.", sentences=("Evidence sentence.",))]

    r1, e1 = run_factscore_binary(tasks, cache, estimate_only=True)
    r2, e2 = run_medscore_grounded(tasks, cache, estimate_only=True)
    r3, e3 = run_medscore_internal(tasks, cache, estimate_only=True)
    r4a, r4b, e4 = run_veriscore_filter_and_verify(tasks, cache, estimate_only=True)
    r5, e5 = run_safe_iterative(tasks, {"E1": ["Evidence sentence."]}, cache, search_tool, estimate_only=True)

    assert r1 == r2 == r3 == r4a == r4b == r5 == []
    assert all(e["est_cost_usd"] > 0.0 for e in (e1, e2, e3, e4, e5))


def test_comparator_matrix_schema_and_no_nan_primary() -> None:
    """8. Validates consolidated CSV column set, family tags, and numeric invariants on mocked inputs."""
    core_mock: dict[str, Any] = {c: 0.5 for c in _CORE_METRIC_COLUMNS}
    core_mock.update(
        {
            "n_claims": 120,
            "n_true": 80,
            "n_false": 13,
            "n_decided": 93,
            "n_accepted": 30,
            "n_flagged": 4,
            "false_flagged_raw": 3,
            "false_accepted_raw": 1,
            "true_flagged_raw": 1,
            "coverage": 0.25,
            "precision": 0.96,
            "base_rate": 0.86,
            "precision_over_base": 0.10,
            "false_sensitivity": 0.23,
            "false_flag_rate": 0.0125,
        }
    )

    p2_df = pd.DataFrame(
        [
            {
                "regime_id": "curated_plus_pubmed_joint",
                "checker_id": "gpt61_sol_holistic",
                "threshold_mode": "discrete_3class",
                "eval_split": "test_random",
                "weight_col": "unweighted",
                **core_mock,
                "retrieval_ms_per_claim": 25.0,
                "checker_sec_per_claim": 3.8,
                "cost_usd_per_1k": 1.48,
            }
        ]
    )
    align_df = pd.DataFrame(
        [
            {
                "regime_id": "curated_plus_pubmed_joint",
                "checker_id": "alignscore",
                "model_name": "AlignScore-large",
                "threshold_mode": "dev_tuned",
                "eval_split": "test_random",
                "weight_col": "unweighted",
                **core_mock,
                "retrieval_ms_per_claim": 25.0,
                "checker_sec_per_claim": 0.04,
                "cost_usd_per_1k": 0.0,
                "exam_false_accept_rate": 0.12,
                "exam_contradiction_catch_rate": 0.0,
            }
        ]
    )
    medgemma_df = pd.DataFrame(
        [
            {
                "regime_id": "closed_book",
                "checker_id": "medgemma_4b_closed_book",
                "model_name": "google/medgemma-4b-it",
                "threshold_mode": "discrete_3class",
                "eval_split": "test_random",
                "weight_col": "unweighted",
                **core_mock,
                "retrieval_ms_per_claim": 0.0,
                "checker_sec_per_claim": 1.2,
                "cost_usd_per_1k": 0.0,
            }
        ]
    )
    sc_df = pd.DataFrame(
        [
            {
                "regime_id": "curated_plus_pubmed_joint",
                "checker_id": "gpt61_sol_sc",
                "model_name": "openai:gpt-6.1-sol",
                "consensus_rule": "sc_majority",
                "eval_split": "test_random",
                "weight_col": "unweighted",
                **core_mock,
                "delta_cov_vs_k1": -0.01,
                "mcnemar_p_vs_k1": 0.5,
                "delta_prec_vs_k1": 0.02,
                "checker_sec_per_claim": 18.0,
                "cost_usd_per_1k": 7.4,
            }
        ]
    )
    pipe_df = pd.DataFrame(
        [
            {
                "pipeline_id": "safe_iterative",
                "model_name": "gpt-4o-mini",
                "evidence_regime": "dynamic_safe_search",
                "eval_split": "test_random",
                "weight_col": "unweighted",
                **core_mock,
                "checker_sec_per_claim": 2.4,
                "cost_usd_per_1k": 0.45,
            }
        ]
    )

    mat = consolidate_comparator_matrix(
        phase2_df=p2_df,
        alignscore_df=align_df,
        medgemma_df=medgemma_df,
        reasoning_sc_df=sc_df,
        pipelines_df=pipe_df,
    )
    assert list(mat.columns) == list(COMPARATOR_MATRIX_COLUMNS)
    assert len(mat) == 5
    assert set(mat["comparator_family"]) == {
        "general_llm_holistic",
        "alignment_metric",
        "closed_book",
        "reasoning_sc",
        "factuality_pipeline",
    }
    validate_comparator_matrix(mat)
