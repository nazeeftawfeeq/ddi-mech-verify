"""Offline unit tests for AlignScore-large, MedGemma-4B, and Adversarial Exam (8 tests, $0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.v2.adversarial_exam import (
    PERTURBATION_KINDS,
    AdversarialExamPack,
    evaluate_adversarial_exam,
    load_or_build_adversarial_exam_packs,
    packs_to_dataframe,
)
from src.v2.checkers import (
    B1_HOLISTIC_PROMPT,
    CheckerCache,
    CheckerResult,
    CheckerTask,
    get_checker_spec,
    results_to_masks,
    score_tasks_with_checker,
)
from src.v2.phase3_models import (
    B2_CLOSED_BOOK_PROMPT,
    CLOSED_BOOK_EVIDENCE_SHA256,
    AlignScoreRunner,
    MedGemmaRunner,
    aggregate_alignscore_nli_sp,
    build_closed_book_messages,
    chunk_context_alignscore,
    load_alignscore_state_dict,
    resolve_medgemma_backend,
    strip_alignscore_state_dict,
)


def test_alignscore_chunking_and_nli_sp_aggregation() -> None:
    """1. Verifies sentence-aware ~350-word chunking, max-over-chunks, mean-over-claim-sents, and p_contra."""
    s1 = " ".join(["warfarin"] * 200) + "."
    s2 = " ".join(["fluconazole"] * 200) + "."
    s3 = "CYP2C9 inhibition raises exposure."
    chunks = chunk_context_alignscore(f"{s1} {s2} {s3}", max_chunk_words=350)
    assert len(chunks) == 2
    assert len(chunks[0].split()) <= 350
    assert len(chunks[1].split()) <= 350

    # 2 chunks x 2 claim sentences:
    # sent 0 max entail = max(0.20, 0.90) = 0.90
    # sent 1 max entail = max(0.70, 0.50) = 0.70
    # align_score = (0.90 + 0.70) / 2 = 0.80; max p_contra = 0.65
    pair_probs = [
        (0, 0, 0.20, 0.65),
        (1, 0, 0.90, 0.05),
        (0, 1, 0.70, 0.10),
        (1, 1, 0.50, 0.30),
    ]
    align_score, max_contra = aggregate_alignscore_nli_sp(pair_probs, n_claim_sents=2)
    assert align_score == pytest.approx(0.80, abs=1e-6)
    assert max_contra == pytest.approx(0.65, abs=1e-6)


def test_alignscore_empty_pack_returns_zero() -> None:
    """2. Empty evidence pack returns raw_prob=0.0, verdict='INSUFFICIENT', zero model call."""
    runner = AlignScoreRunner(verify_sanity=False)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Model inference must not be called on empty packs")

    runner._predict_tri_probs = _boom  # type: ignore[method-assign]
    task = CheckerTask(claim_id="C1", claim_text="Drug A inhibits CYP3A4.", sentences=())
    results = runner.score_batch([task])
    assert len(results) == 1
    assert results[0].raw_prob == 0.0
    assert results[0].verdict == "INSUFFICIENT"
    assert not results[0].failed


def test_alignscore_state_dict_prefix_stripping() -> None:
    """3. Verifies Lightning 'model.' prefix stripping and missing-key assertion catches corrupted checkpoints."""

    class _TinyAlignNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = nn.Linear(4, 4)
            self.bin_layer = nn.Linear(4, 2)
            self.tri_layer = nn.Linear(4, 3)
            self.reg_layer = nn.Linear(4, 1)

    net = _TinyAlignNet()
    raw_sd = {f"model.{k}": v.clone() for k, v in net.state_dict().items()}
    # Add allowed non-parameter buffer key to ensure it does not trigger failure.
    raw_sd["model.base_model.embeddings.position_ids"] = torch.arange(8)

    stripped = strip_alignscore_state_dict({"state_dict": raw_sd})
    assert "base_model.weight" in stripped
    assert "tri_layer.weight" in stripped
    missing, unexpected = load_alignscore_state_dict(net, {"state_dict": raw_sd})
    assert missing == []
    assert unexpected == []

    # Corrupted checkpoint missing tri_layer.weight must raise RuntimeError.
    corrupted = dict(raw_sd)
    del corrupted["model.tri_layer.weight"]
    with pytest.raises(RuntimeError, match="state_dict mismatch"):
        load_alignscore_state_dict(net, {"state_dict": corrupted})


def test_medgemma_grounded_and_closed_book_prompts(tmp_path: Path) -> None:
    """4. Grounded uses B1_HOLISTIC_PROMPT, closed-book uses b2_cb_v1 and is NOT zeroed out by n_sentences == 0."""
    runner_g = MedGemmaRunner(mode="grounded", backend="ollama")
    task_g = CheckerTask(claim_id="C1", claim_text="Drug A inhibits CYP3A4.", sentences=("Evidence 1.",))
    msgs_g = runner_g._build_messages(task_g)
    assert msgs_g[0]["content"] == B1_HOLISTIC_PROMPT

    runner_cb = MedGemmaRunner(mode="closed_book", backend="ollama")
    task_cb = CheckerTask(
        claim_id="C2",
        claim_text="Ketoconazole inhibits CYP3A4.",
        sentences=(),
        evidence_sha256=CLOSED_BOOK_EVIDENCE_SHA256,
    )
    msgs_cb = runner_cb._build_messages(task_cb)
    assert msgs_cb == build_closed_book_messages(task_cb.claim_text)
    assert msgs_cb[0]["content"] == B2_CLOSED_BOOK_PROMPT

    # Verify results_to_masks & score_tasks_with_checker do NOT zero out closed-book on n_sentences=0.
    spec_cb = get_checker_spec("medgemma_4b_closed_book")
    assert spec_cb.is_closed_book is True
    cache = CheckerCache(tmp_path / "cb_cache.jsonl")

    def _fake_runner(tasks: list[CheckerTask]) -> list[CheckerResult]:
        return [
            CheckerResult(
                cache_key=f"k_{t.claim_id}",
                checker_id=spec_cb.checker_id,
                prompt_version=spec_cb.prompt_version,
                claim_id=t.claim_id,
                evidence_sha256=CLOSED_BOOK_EVIDENCE_SHA256,
                raw_prob=None,
                verdict="SUPPORTED",
                reasoning="Known strong CYP3A4 inhibitor.",
            )
            for t in tasks
        ]

    # Use proper cache key via score_tasks_with_checker contract
    from src.v2.checkers import make_checker_cache_key

    def _fake_runner_exact(tasks: list[CheckerTask]) -> list[CheckerResult]:
        return [
            CheckerResult(
                cache_key=make_checker_cache_key(
                    spec_cb.checker_id, spec_cb.prompt_version, t.claim_id, CLOSED_BOOK_EVIDENCE_SHA256
                ),
                checker_id=spec_cb.checker_id,
                prompt_version=spec_cb.prompt_version,
                claim_id=t.claim_id,
                evidence_sha256=CLOSED_BOOK_EVIDENCE_SHA256,
                raw_prob=None,
                verdict="SUPPORTED",
                reasoning="Known strong CYP3A4 inhibitor.",
            )
            for t in tasks
        ]

    scored, _ = score_tasks_with_checker(
        "medgemma_4b_closed_book", [task_cb], cache, custom_runner=_fake_runner_exact
    )
    acc, flg = results_to_masks(spec_cb, scored, [0])
    assert bool(acc[0]) is True
    assert bool(flg[0]) is False


def test_medgemma_ollama_response_parsing_and_retry(tmp_path: Path) -> None:
    """5. Mocked Ollama HTTP responses test valid JSON, fenced JSON, and retry-without-caching on malformed JSON."""

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeSession:
        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)
            self.calls = 0

        def post(self, url: str, json: dict[str, Any], timeout: float) -> _FakeResp:
            txt = self._responses[self.calls]
            self.calls += 1
            return _FakeResp(
                {"message": {"content": txt}, "prompt_eval_count": 50, "eval_count": 20}
            )

    # First call malformed, second call fenced valid JSON -> recovers on retry!
    sess_ok = _FakeSession(
        [
            "not json at all",
            '```json\n{"verdict": "contradicted", "quote": "induces CYP3A4", "reasoning": "Opposite action."}\n```',
        ]
    )
    runner_ok = MedGemmaRunner(mode="grounded", backend="ollama", max_retries=2, session=sess_ok)  # type: ignore[arg-type]
    task = CheckerTask(claim_id="C1", claim_text="Drug A inhibits CYP3A4.", sentences=("Drug A induces CYP3A4.",))
    res_ok = runner_ok.score_one(task)
    assert not res_ok.failed
    assert res_ok.verdict == "CONTRADICTED"
    assert sess_ok.calls == 2

    # All attempts malformed -> failed=True and NOT written to CheckerCache.
    sess_bad = _FakeSession(["bad1", "bad2", "bad3"])
    runner_bad = MedGemmaRunner(mode="grounded", backend="ollama", max_retries=2, session=sess_bad)  # type: ignore[arg-type]
    res_bad = runner_bad.score_one(task)
    assert res_bad.failed is True
    assert sess_bad.calls == 3

    cache = CheckerCache(tmp_path / "medgemma_test_cache.jsonl")
    cache.put(res_bad)
    assert len(cache) == 0


def test_medgemma_backend_auto_detection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """6. Verifies `auto` selects `transformers` when HF token is valid and falls back to `ollama` otherwise."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    missing_tok_file = tmp_path / "no_token_here"

    assert resolve_medgemma_backend("auto", hf_token=None, hf_token_path=missing_tok_file) == "ollama"
    assert resolve_medgemma_backend("auto", hf_token="hf_test_token_123", hf_token_path=missing_tok_file) == "transformers"

    monkeypatch.setenv("HF_TOKEN", "hf_env_token_456")
    assert resolve_medgemma_backend("auto", hf_token=None, hf_token_path=missing_tok_file) == "transformers"

    monkeypatch.delenv("HF_TOKEN", raising=False)
    tok_file = tmp_path / "hf_token"
    tok_file.write_text("hf_file_token_789\n", encoding="utf-8")
    assert resolve_medgemma_backend("auto", hf_token=None, hf_token_path=tok_file) == "transformers"
    assert resolve_medgemma_backend("ollama", hf_token="hf_any") == "ollama"


def test_adversarial_exam_builder_count_and_determinism() -> None:
    """7. Verifies 126 falsified perturbed items, exact evidence_sha256 stability, and perturbation kinds."""
    packs_a = load_or_build_adversarial_exam_packs()
    packs_b = load_or_build_adversarial_exam_packs()
    assert len(packs_a) == 126
    assert [p.item_id for p in packs_a] == [p.item_id for p in packs_b]
    assert [p.evidence_sha256 for p in packs_a] == [p.evidence_sha256 for p in packs_b]
    assert all(len(p.sentences) > 0 for p in packs_a)
    kinds_present = {p.perturbation_kind for p in packs_a}
    assert set(PERTURBATION_KINDS).issubset(kinds_present)


def test_adversarial_exam_metrics_math() -> None:
    """8. Verifies false_accept_rate, rejection_rate, contradiction_catch_rate, and per-perturbation FARs."""
    packs = [
        AdversarialExamPack("i1", "b1", "action_flip", "c1", ("s1",), "sha1", "E1"),
        AdversarialExamPack("i2", "b2", "action_flip", "c2", ("s2",), "sha2", "E1"),
        AdversarialExamPack("i3", "b3", "direction_flip", "c3", ("s3",), "sha3", "E1"),
        AdversarialExamPack("i4", "b4", "paralog_swap", "c4", ("s4",), "sha4", "E2"),
        AdversarialExamPack("i5", "b5", "partner_swap", "c5", ("s5",), "sha5", "E1"),
        AdversarialExamPack("i6", "b6", "object_swap", "c6", ("s6",), "sha6", "E5"),
    ]
    df = packs_to_dataframe(packs)
    accepted = np.array([True, False, True, False, False, False])
    flagged = np.array([False, True, False, True, True, False])
    m = evaluate_adversarial_exam(
        df,
        accepted,
        flagged,
        comparator_id="dummy",
        model_name="dummy_model",
        threshold_or_rule="discrete_3class",
        latencies=[0.5] * 6,
        costs=[0.002] * 6,
    )
    assert m["n_items"] == 6
    assert m["n_false_accepted"] == 2
    assert m["false_accept_rate"] == pytest.approx(2 / 6)
    assert m["rejection_rate"] == pytest.approx(4 / 6)
    assert m["n_contradicted"] == 3
    assert m["contradiction_catch_rate"] == pytest.approx(3 / 6)
    assert m["far_action_flip"] == pytest.approx(0.5)
    assert m["far_direction_flip"] == pytest.approx(1.0)
    assert m["far_paralog_swap"] == pytest.approx(0.0)
    assert m["far_partner_swap"] == pytest.approx(0.0)
    assert m["far_object_swap"] == pytest.approx(0.0)
    assert m["sec_per_claim"] == pytest.approx(0.5)
    assert m["cost_usd_per_1k"] == pytest.approx(2.0)
