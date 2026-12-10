"""Offline unit tests for Model B 4-bit QLoRA MedGemma verifier (Phase 5C, §10).

Zero network calls, zero GPU downloads, zero mutation of `data/gold/`.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.v2.train_medgemma_qlora import load_and_verify_training_corpus
from src.v2.benchmark import UnifiedBenchmark
from src.v2.conformal_calibration import (
    IDX_CONTRADICTED,
    IDX_INSUFFICIENT,
    IDX_SUPPORTED,
)
from src.v2.kb_linearizer import MODE_PROSE_ONLY, MODE_PROSE_PLUS_KB
from src.v2.local_qlora import (
    JSON_VERDICT_PREFIX,
    QloraPredictionCache,
    QloraPredictionRecord,
    assert_vision_frozen_and_lm_only_trainable,
    build_prompt_completion_example,
    build_qlora_messages,
    build_training_target_json,
    compute_example_sample_weight,
    compute_weighted_completion_loss,
    freeze_vision_and_projector,
    make_qlora_cache_key,
    parse_qlora_json_response,
    resolve_and_verify_verdict_token_ids,
    score_verdict_logprobs_batch,
    select_lm_lora_target_modules,
)
from src.v2.training_corpus import (
    BUCKET_KB_DUAL_ROLE,
    LABEL_CONTRADICTED,
    LABEL_INSUFFICIENT,
    LABEL_SUPPORTED,
)


# ---------------------------------------------------------------------------
# Lightweight Offline Stubs
# ---------------------------------------------------------------------------


class _SubwordChatTokenizerStub:
    """Deterministic stub mimicking Gemma 3 multi-token verdicts & chat template."""

    pad_token_id: int = 0
    eos_token_id: int = 1
    bos_token_id: int = 2

    def __init__(self, *, collide_first_subword: bool = False) -> None:
        # Exact Gemma 3 multi-token verdict structure:
        #   "supported" -> [10]
        #   "insufficient" -> [11, 12]
        #   "contradicted" -> [13, 14] (or [11, 14] when testing collision guard)
        self._fixed_pieces: dict[str, list[int]] = {
            JSON_VERDICT_PREFIX: [3, 4, 5],
            "supported": [10],
            "insufficient": [11, 12],
            "contradicted": [11, 14] if collide_first_subword else [13, 14],
        }
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<p0>": 3,
            "<p1>": 4,
            "<p2>": 5,
            "sup": 10,
            "ins_0": 11,
            "ins_1": 12,
            "con_0": 13,
            "con_1": 14,
            "<end_of_turn>": 15,
            "<model>": 16,
        }

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = False,
        tokenize: bool = False,
    ) -> str:
        assert tokenize is False
        parts: list[str] = ["<bos>"]
        for m in messages:
            parts.append(f"<{m['role']}> {m['content']} <end_of_turn>")
        if add_generation_prompt:
            parts.append("<model>")
        return " ".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        s = str(text)
        if s in self._fixed_pieces:
            return list(self._fixed_pieces[s])
        # Handle prefix + verdict exact concatenation
        if s.startswith(JSON_VERDICT_PREFIX):
            rest = s[len(JSON_VERDICT_PREFIX) :]
            if rest in self._fixed_pieces:
                return list(self._fixed_pieces[JSON_VERDICT_PREFIX]) + list(
                    self._fixed_pieces[rest]
                )
        ids: list[int] = []
        for tok in s.split():
            if tok not in self._vocab:
                self._vocab[tok] = max(self._vocab.values()) + 1
            ids.append(self._vocab[tok])
        return ids


class _StubDynamicCache:
    """Minimal KV cache supporting `.crop(target_len)` for offline multi-token scoring tests."""

    def __init__(self, seq: torch.Tensor) -> None:
        self.seq = seq.clone()

    def crop(self, target_len: int) -> None:
        self.seq = self.seq[:, : int(target_len)].clone()


class _ToyBigramCausalLM(nn.Module):
    """Exact deterministic causal LM whose next-token logits depend on the previous token.

    Supports both uncached full-sequence forward passes and KV-cached incremental passes so
    we can prove `score_verdict_logprobs_batch` computes exact `sum_t log P(w_t | prefix, w_<t)`.
    """

    def __init__(self, vocab_size: int = 32) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        # Fixed transition logit table [prev_tok, next_tok]
        table = torch.full((vocab_size, vocab_size), -4.0, dtype=torch.float32)
        # From prefix last token (5) -> token 0 of each verdict
        table[5, 10] = 0.5   # "supported" [10]
        table[5, 11] = 1.2   # "insufficient" first token [11]
        table[5, 13] = 2.0   # "contradicted" first token [13]
        # From token 11 -> token 12 ("insufficient" second token)
        table[11, 12] = 0.8
        # From token 13 -> token 14 ("contradicted" second token)
        table[13, 14] = 2.5
        self.register_buffer("transition", table)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: _StubDynamicCache | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        if past_key_values is not None:
            past_key_values.seq = torch.cat([past_key_values.seq, input_ids], dim=1)
            new_pkv = past_key_values
        elif use_cache:
            new_pkv = _StubDynamicCache(input_ids)
        else:
            new_pkv = None
        logits = self.transition[input_ids]  # [B, T, V]
        return SimpleNamespace(logits=logits, past_key_values=new_pkv)


class _DummyMultimodalGemma3(nn.Module):
    """Mirrors `Gemma3ForConditionalGeneration` hierarchy (vision_tower + projector + language_model)."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.encoder = nn.Module()
        self.model.vision_tower.encoder.q_proj = nn.Linear(4, 4)
        self.model.vision_tower.encoder.k_proj = nn.Linear(4, 4)
        self.model.vision_tower.encoder.v_proj = nn.Linear(4, 4)
        self.model.multi_modal_projector = nn.Module()
        self.model.multi_modal_projector.proj = nn.Linear(4, 4)

        self.model.language_model = nn.Module()
        layer0 = nn.Module()
        layer0.self_attn = nn.Module()
        layer0.self_attn.q_proj = nn.Linear(4, 4)
        layer0.self_attn.k_proj = nn.Linear(4, 4)
        layer0.self_attn.v_proj = nn.Linear(4, 4)
        layer0.self_attn.o_proj = nn.Linear(4, 4)
        layer0.mlp = nn.Module()
        layer0.mlp.gate_proj = nn.Linear(4, 4)
        layer0.mlp.up_proj = nn.Linear(4, 4)
        layer0.mlp.down_proj = nn.Linear(4, 4)
        self.model.language_model.layers = nn.ModuleList([layer0])
        self.lm_head = nn.Linear(4, 8)


def _make_stub_benchmark(dev_drugs: tuple[str, str], test_drugs: tuple[str, str]) -> UnifiedBenchmark:
    dev_pairs = pd.DataFrame([{"pair_id": "P1", "id_a": dev_drugs[0], "id_b": dev_drugs[1]}])
    test_pairs = pd.DataFrame([{"pair_id": "P2", "id_a": test_drugs[0], "id_b": test_drugs[1]}])
    return UnifiedBenchmark(
        all_claims=pd.DataFrame(),
        dev_pairs=dev_pairs,
        test_pairs=test_pairs,
        test_pool_size=0,
        test_s1_size=0,
        test_s2_size=0,
    )


# ---------------------------------------------------------------------------
# 6 Required Offline Unit Tests (§10)
# ---------------------------------------------------------------------------


def test_qlora_prompt_completion_loss_masking_sets_prompt_to_minus_100() -> None:
    """Test #1: Prompt tokens are masked to -100, completion stays intact, and 1.3x class weighting applies."""
    tok = _SubwordChatTokenizerStub()
    msgs = build_qlora_messages(
        "DrugA inhibits CYP3A4.",
        "Clinical study showed DrugA strongly inhibits CYP3A4.",
        "[FDA-CYP] DrugA is a strong clinical inhibitor of CYP3A4.",
        input_mode=MODE_PROSE_PLUS_KB,
    )
    target = build_training_target_json(
        LABEL_CONTRADICTED,
        "DrugA induces CYP3A4.",
        "DrugA strongly inhibits CYP3A4.",
        "[FDA-CYP] DrugA is a strong clinical inhibitor of CYP3A4.",
        source_bucket="kb_contrastive_exclusive",
        corruption_kind="pk_polarity_flip",
    )
    assert target.startswith(JSON_VERDICT_PREFIX)

    w_con = compute_example_sample_weight(LABEL_CONTRADICTED, "kb_contrastive_exclusive", 1.3)
    w_dual = compute_example_sample_weight(LABEL_INSUFFICIENT, BUCKET_KB_DUAL_ROLE, 1.3)
    w_sup = compute_example_sample_weight(LABEL_SUPPORTED, "fda_ddinter_pos_grounded", 1.3)
    assert w_con == pytest.approx(1.3)
    assert w_dual == pytest.approx(1.3)
    assert w_sup == pytest.approx(1.0)

    ex = build_prompt_completion_example(tok, msgs, target, max_length=256, sample_weight=w_con)
    prompt_str = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    n_prompt = len(tok.encode(prompt_str, add_special_tokens=False))

    assert len(ex["input_ids"]) == len(ex["attention_mask"]) == len(ex["labels"])
    # Every prompt token MUST be masked to -100
    assert all(lbl == -100 for lbl in ex["labels"][:n_prompt])
    # Every completion token MUST equal its corresponding input_id
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
    assert len(ex["labels"][n_prompt:]) > 0

    # Verify weighted completion loss ignores prompt tokens and honors sample_weights
    vocab = max(ex["input_ids"]) + 8
    seq_len = len(ex["input_ids"])
    logits = torch.zeros((2, seq_len, vocab), dtype=torch.float32)
    labels = torch.tensor([ex["labels"], ex["labels"]], dtype=torch.long)
    # Perturb logits on masked prompt positions -> must have ZERO effect on loss
    logits_perturbed = logits.clone()
    logits_perturbed[:, : max(1, n_prompt - 2), :] = 99.0
    sw_one = torch.tensor([1.0, 1.0])
    sw_heavy = torch.tensor([1.3, 1.3])
    loss_base = compute_weighted_completion_loss(logits, labels, sw_one)
    loss_pert = compute_weighted_completion_loss(logits_perturbed, labels, sw_one)
    loss_heavy = compute_weighted_completion_loss(logits, labels, sw_heavy)
    assert torch.allclose(loss_base, loss_pert, atol=1e-6)
    assert torch.allclose(loss_heavy, loss_base * 1.3, atol=1e-5)


def test_qlora_target_module_filter_excludes_vision_tower() -> None:
    """Test #2: LoRA module selector picks ONLY language_model projections and freezes vision/projector."""
    dummy = _DummyMultimodalGemma3()
    targets = select_lm_lora_target_modules(dummy)
    assert len(targets) == 7
    assert all("language_model" in name for name in targets)
    assert not any("vision_tower" in name for name in targets)
    assert not any("multi_modal_projector" in name for name in targets)
    assert not any("lm_head" in name for name in targets)

    # Before freezing vision_tower, hard assertion must FAIL
    with pytest.raises(RuntimeError, match="Vision/projector parameters must remain frozen"):
        assert_vision_frozen_and_lm_only_trainable(dummy)

    # After freezing vision_tower & projector, assertion must PASS
    n_elems, n_tensors = freeze_vision_and_projector(dummy)
    assert n_elems > 0 and n_tensors == 8  # 4 linear layers x (weight + bias)
    trainable, total = assert_vision_frozen_and_lm_only_trainable(dummy)
    assert 0 < trainable < total
    for name, p in dummy.named_parameters():
        if "vision_tower" in name or "multi_modal_projector" in name:
            assert p.requires_grad is False


def test_qlora_distinct_verdict_subwords_and_exact_multitoken_logprob_scoring() -> None:
    """Test #3: Enforces distinct first subwords and computes exact multi-token sum log P(w_t | prefix, w_<t)."""
    tok = _SubwordChatTokenizerStub(collide_first_subword=False)
    prefix_ids, v_map = resolve_and_verify_verdict_token_ids(tok, JSON_VERDICT_PREFIX)
    assert prefix_ids == [3, 4, 5]
    assert v_map == {"supported": [10], "insufficient": [11, 12], "contradicted": [13, 14]}

    # Colliding first subword must raise ValueError at load time
    tok_bad = _SubwordChatTokenizerStub(collide_first_subword=True)
    with pytest.raises(ValueError, match="distinct first subword IDs"):
        resolve_and_verify_verdict_token_ids(tok_bad, JSON_VERDICT_PREFIX)

    # Exact multi-token log-prob check against hand-computed reference
    lm = _ToyBigramCausalLM(vocab_size=32)
    in_ids = torch.tensor([[2, 3, 4, 5], [0, 3, 4, 5]], dtype=torch.long)
    attn = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1]], dtype=torch.long)

    lp_cached = score_verdict_logprobs_batch(lm, in_ids, attn, v_map, use_kv_cache=True)
    lp_uncached = score_verdict_logprobs_batch(lm, in_ids, attn, v_map, use_kv_cache=False)
    assert lp_cached.shape == (2, 3)
    assert np.allclose(lp_cached, lp_uncached, atol=1e-6)

    # Hand-compute exact multi-token log-probs from lm.transition
    lp_from_5 = F.log_softmax(lm.transition[5], dim=-1)
    lp_from_11 = F.log_softmax(lm.transition[11], dim=-1)
    lp_from_13 = F.log_softmax(lm.transition[13], dim=-1)
    exp_sup = float(lp_from_5[10].item())
    exp_ins = float((lp_from_5[11] + lp_from_11[12]).item())
    exp_con = float((lp_from_5[13] + lp_from_13[14]).item())

    for row_i in range(2):
        assert lp_cached[row_i, IDX_SUPPORTED] == pytest.approx(exp_sup, abs=1e-5)
        assert lp_cached[row_i, IDX_INSUFFICIENT] == pytest.approx(exp_ins, abs=1e-5)
        assert lp_cached[row_i, IDX_CONTRADICTED] == pytest.approx(exp_con, abs=1e-5)
    # Contradicted has highest combined multi-token log-prob
    assert int(np.argmax(lp_cached[0])) == IDX_CONTRADICTED


def test_qlora_json_response_parser_and_malformed_rejection() -> None:
    """Test #4: Strict JSON parser accepts valid 3-class responses and rejects malformed/invalid outputs."""
    valid_raw = (
        '{"verdict": "contradicted", "quote": "no clinically meaningful effect on AUC", '
        '"reasoning": "The clinical study reports no significant interaction."}'
    )
    parsed = parse_qlora_json_response(valid_raw)
    assert parsed == (
        "CONTRADICTED",
        "no clinically meaningful effect on AUC",
        "The clinical study reports no significant interaction.",
    )

    # Fenced JSON still parses cleanly
    fenced = '```json\n{"verdict": "Supported", "quote": "inhibits CYP3A4", "reasoning": "Direct match."}\n```'
    assert parse_qlora_json_response(fenced) == ("SUPPORTED", "inhibits CYP3A4", "Direct match.")

    # Malformed / truncated / unknown-verdict / non-string responses MUST return None
    assert parse_qlora_json_response("") is None
    assert parse_qlora_json_response("The claim is supported by evidence.") is None
    assert parse_qlora_json_response('{"verdict": "maybe", "quote": "", "reasoning": ""}') is None
    assert parse_qlora_json_response('{"verdict": "supported", "quote": "truncated...') is None
    assert parse_qlora_json_response('{"verdict": 123, "quote": "", "reasoning": ""}') is None
    assert parse_qlora_json_response('{"verdict": "supported", "quote": ["not", "str"]}') is None


def test_qlora_cache_never_stores_failed_parses(tmp_path: Path) -> None:
    """Test #5: Append-only QLoRA JSONL cache persists valid predictions and rejects failed/NaN records."""
    cache_file = tmp_path / "qlora_preds.jsonl"
    cache = QloraPredictionCache(cache_file)

    k_ok = make_qlora_cache_key("mg_kb", MODE_PROSE_PLUS_KB, "curated_only", "C001", "sha1")
    k_fail = make_qlora_cache_key("mg_kb", MODE_PROSE_PLUS_KB, "curated_only", "C002", "sha2")
    k_nan = make_qlora_cache_key("mg_kb", MODE_PROSE_PLUS_KB, "curated_only", "C003", "sha3")

    rec_ok = QloraPredictionRecord(
        cache_key=k_ok,
        model_variant="mg_kb",
        backbone="google/medgemma-4b-it",
        input_mode=MODE_PROSE_PLUS_KB,
        regime="curated_only",
        claim_id="C001",
        evidence_sha256="sha1",
        logit_sup=-3.0,
        logit_ins=-1.5,
        logit_con=-0.1,
        prob_sup=0.04,
        prob_ins=0.19,
        prob_con=0.77,
        generated_verdict="CONTRADICTED",
        quote="no effect on AUC",
        reasoning="Clinical study refutes interaction.",
        latency_sec=0.45,
        failed=False,
        timestamp="2026-12-09T00:00:00+00:00",
    )
    rec_failed = QloraPredictionRecord(
        **{**rec_ok.to_record(), "cache_key": k_fail, "claim_id": "C002", "generated_verdict": "", "failed": True}
    )
    rec_nan = QloraPredictionRecord(
        **{**rec_ok.to_record(), "cache_key": k_nan, "claim_id": "C003", "logit_con": float("nan")}
    )

    written = cache.put_many([rec_ok, rec_failed, rec_nan])
    assert written == 1
    assert len(cache) == 1
    assert cache.get(k_ok) is not None
    assert cache.get(k_fail) is None
    assert cache.get(k_nan) is None

    # Reload from disk and verify only the valid record exists
    reloaded = QloraPredictionCache(cache_file)
    assert len(reloaded) == 1
    got = reloaded.get(k_ok)
    assert got is not None
    assert got.generated_verdict == "CONTRADICTED"
    assert got.quote == "no effect on AUC"


def test_qlora_dry_run_enforces_zero_benchmark_drug_leakage(tmp_path: Path) -> None:
    """Test #6: Phase 5C corpus loader enforces zero Dev/Test ID, surface-name, and train/val overlap."""
    vocab_csv = tmp_path / "vocab.csv"
    pd.DataFrame(
        [
            {"DrugBank ID": "DB00001", "Common name": "Warfarin", "Synonyms": "Coumadin"},
            {"DrugBank ID": "DB00002", "Common name": "Ketoconazole", "Synonyms": "Nizoral"},
            {"DrugBank ID": "DB00003", "Common name": "Rifampin", "Synonyms": "Rifampicin"},
            {"DrugBank ID": "DB00004", "Common name": "Midazolam", "Synonyms": "Versed"},
            {"DrugBank ID": "DB99001", "Common name": "Fluvoxamine", "Synonyms": "Luvox"},
            {"DrugBank ID": "DB99002", "Common name": "Theophylline", "Synonyms": "TheoDur"},
            {"DrugBank ID": "DB99003", "Common name": "Pantoprazole", "Synonyms": "Protonix"},
            {"DrugBank ID": "DB99004", "Common name": "Atovaquone", "Synonyms": "Mepron"},
        ]
    ).to_csv(vocab_csv, index=False)

    bench = _make_stub_benchmark(("DB00001", "DB00002"), ("DB00003", "DB00004"))
    rows = [
        {
            "example_id": "q1",
            "source_bucket": "kb_contrastive_exclusive",
            "claim_text": "Fluvoxamine induces CYP1A2 metabolism of Theophylline.",
            "evidence_text": "Fluvoxamine is a strong CYP1A2 inhibitor.",
            "kb_text": "[FDA-CYP] Fluvoxamine is a strong clinical inhibitor of CYP1A2.",
            "label": "CONTRADICTED",
            "drug_a_id": "DB99001",
            "drug_b_id": "DB99002",
            "drug_a": "Fluvoxamine",
            "drug_b": "Theophylline",
            "corruption_kind": "pk_polarity_flip",
            "val_split": "train",
        },
        {
            "example_id": "q2",
            "source_bucket": "kb_dual_role_insufficient",
            "claim_text": "Pantoprazole inhibits CYP2C19.",
            "evidence_text": "Pantoprazole is metabolized by CYP2C19.",
            "kb_text": "[FDA-CYP] Pantoprazole is a clinical substrate of CYP2C19.",
            "label": "INSUFFICIENT",
            "drug_a_id": "DB99003",
            "drug_b_id": "DB99004",
            "drug_a": "Pantoprazole",
            "drug_b": "Atovaquone",
            "corruption_kind": "substrate_vs_inhibitor_same_cyp",
            "val_split": "val",
        },
    ]

    clean_p = tmp_path / "clean.parquet"
    pd.DataFrame(rows).to_parquet(clean_p, index=False)
    df_ok = load_and_verify_training_corpus(clean_p, bench, vocab_csv)
    assert len(df_ok) == 2

    # Test drug ID leak blocked
    leak_p = tmp_path / "leak.parquet"
    pd.DataFrame([dict(rows[0], drug_b_id="DB00004"), rows[1]]).to_parquet(leak_p, index=False)
    with pytest.raises(ValueError):
        load_and_verify_training_corpus(leak_p, bench, vocab_csv)

    # Test drug synonym surface-name leak in kb_text blocked
    leak_kb_p = tmp_path / "leak_kb.parquet"
    pd.DataFrame([dict(rows[0], kb_text="Versed is a CYP3A4 substrate."), rows[1]]).to_parquet(
        leak_kb_p, index=False
    )
    with pytest.raises(ValueError):
        load_and_verify_training_corpus(leak_kb_p, bench, vocab_csv)
