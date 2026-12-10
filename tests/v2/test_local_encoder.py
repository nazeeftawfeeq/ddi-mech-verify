"""Offline unit tests for Model A local 3-class encoder (Phase 5B, §10).

Zero network calls, zero GPU downloads, zero mutation of `data/gold/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from scripts.v2.train_local_encoder import load_and_verify_training_corpus
from src.v2.benchmark import UnifiedBenchmark
from src.v2.conformal_calibration import (
    IDX_CONTRADICTED,
    IDX_INSUFFICIENT,
    IDX_SUPPORTED,
)
from src.v2.kb_linearizer import MODE_PROSE_ONLY, MODE_PROSE_PLUS_KB
from src.v2.local_encoder import (
    CANONICAL_ID2LABEL,
    CANONICAL_LABEL2ID,
    EncoderPairDataset,
    EncoderPredictionCache,
    EncoderPredictionRecord,
    MultiClassFocalLoss,
    align_classifier_head_to_canonical,
    compute_inverse_sqrt_class_weights,
    encode_claim_evidence_preserving_kb,
    evaluate_scifact_predictions,
    format_training_example_texts,
    make_encoder_cache_key,
    resolve_canonical_label_permutation,
)


# ---------------------------------------------------------------------------
# Lightweight Offline Stubs
# ---------------------------------------------------------------------------


class _WordTokenizerStub:
    """Deterministic whitespace tokenizer stub with unique integer IDs per token."""

    cls_token_id: int = 1
    sep_token_id: int = 2
    pad_token_id: int = 0

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "<cls>": 1, "<sep>": 2}
        self._id_to_tok: dict[int, str] = {0: "<pad>", 1: "<cls>", 2: "<sep>"}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        toks = str(text or "").split()
        ids: list[int] = []
        for t in toks:
            if t not in self._vocab:
                nid = len(self._vocab)
                self._vocab[t] = nid
                self._id_to_tok[nid] = t
            ids.append(self._vocab[t])
        if add_special_tokens:
            return [self.cls_token_id, *ids, self.sep_token_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._id_to_tok.get(i, "<unk>") for i in ids)


class _DummyNliModel(nn.Module):
    def __init__(self, label2id: dict[str, int]) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            label2id=dict(label2id),
            id2label={v: k for k, v in label2id.items()},
        )
        self.classifier = nn.Linear(4, 3)
        with torch.no_grad():
            self.classifier.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0, 0.0],  # raw class 0
                        [0.0, 2.0, 0.0, 0.0],  # raw class 1
                        [0.0, 0.0, 3.0, 0.0],  # raw class 2
                    ]
                )
            )
            self.classifier.bias.copy_(torch.tensor([10.0, 20.0, 30.0]))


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


def test_label_mapping_alignment_entailment_neutral_contradiction() -> None:
    """Test #1: Head weight/bias permutation maps arbitrary NLI label order onto [SUP, INS, CON]."""
    # Simulate non-canonical order: 0=contradiction, 1=entailment, 2=neutral
    raw_l2i = {"contradiction": 0, "entailment": 1, "neutral": 2}
    perm = resolve_canonical_label_permutation(raw_l2i)
    assert perm == (1, 2, 0)

    model = _DummyNliModel(raw_l2i)
    applied = align_classifier_head_to_canonical(model)
    assert applied == (1, 2, 0)
    assert model.config.id2label == CANONICAL_ID2LABEL
    assert model.config.label2id == CANONICAL_LABEL2ID

    # Verify weight rows and biases moved to exact canonical indices
    assert torch.allclose(model.classifier.weight[IDX_SUPPORTED], torch.tensor([0.0, 2.0, 0.0, 0.0]))
    assert torch.allclose(model.classifier.weight[IDX_INSUFFICIENT], torch.tensor([0.0, 0.0, 3.0, 0.0]))
    assert torch.allclose(model.classifier.weight[IDX_CONTRADICTED], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(model.classifier.bias, torch.tensor([20.0, 30.0, 10.0]))

    # Idempotence: second alignment call must be identity (0, 1, 2) and keep weights identical
    w_before = model.classifier.weight.clone()
    b_before = model.classifier.bias.clone()
    assert align_classifier_head_to_canonical(model) == (0, 1, 2)
    assert torch.allclose(model.classifier.weight, w_before)
    assert torch.allclose(model.classifier.bias, b_before)

    # Also verify MoritzLaurer MNLI order (0=entailment, 1=neutral, 2=contradiction)
    assert resolve_canonical_label_permutation({"entailment": 0, "neutral": 1, "contradiction": 2}) == (0, 1, 2)


def test_focal_loss_finite_and_class_weighted() -> None:
    """Test #2: MultiClassFocalLoss is finite, differentiable, down-weights easy examples, and honors alpha."""
    targets = torch.tensor([0, 0, 0, 0, 1, 2], dtype=torch.long)
    weights = compute_inverse_sqrt_class_weights(targets.numpy(), num_classes=3)
    assert weights.shape == (3,)
    # Rare classes (1, 2) must receive strictly larger weight than frequent class 0
    assert float(weights[2]) > float(weights[0])
    assert pytest.approx(float(weights.mean()), rel=1e-5) == 1.0

    # At gamma=0 with uniform alpha, FocalLoss equals standard cross_entropy
    logits = torch.tensor(
        [[2.0, -1.0, -0.5], [-0.2, 1.5, 0.1], [-1.0, -0.3, 2.2]],
        dtype=torch.float32,
        requires_grad=True,
    )
    y = torch.tensor([0, 1, 2], dtype=torch.long)
    ce_ref = torch.nn.functional.cross_entropy(logits, y)
    fl_gamma0 = MultiClassFocalLoss(gamma=0.0, alpha=None)(logits, y)
    assert torch.allclose(fl_gamma0, ce_ref, atol=1e-6)

    # At gamma=1.5, easy well-classified examples have strictly smaller loss than CE
    fl_weighted = MultiClassFocalLoss(gamma=1.5, alpha=weights)(logits, y)
    assert torch.isfinite(fl_weighted)
    assert float(fl_weighted.item()) > 0.0
    assert float(MultiClassFocalLoss(gamma=1.5, alpha=None)(logits, y).item()) < float(ce_ref.item())

    # Gradient flows cleanly with finite entries
    fl_weighted.backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))


def test_encoder_dataset_truncation_preserves_claim_and_kb() -> None:
    """Test #3: Long retrieved prose is truncated from its tail while claim AND KB remain 100% intact."""
    tok = _WordTokenizerStub()
    long_prose = " ".join(f"proseword{i}" for i in range(400))
    kb_text = "[FDA-CYP] Ritonavir is a strong clinical inhibitor of CYP3A4."
    claim_text = "Ritonavir strongly inhibits CYP3A4 metabolism."

    enc = encode_claim_evidence_preserving_kb(
        tok,
        claim_text,
        long_prose,
        kb_text,
        input_mode=MODE_PROSE_PLUS_KB,
        max_length=64,
        max_claim_tokens=20,
        max_kb_tokens=30,
    )
    assert len(enc["input_ids"]) <= 64
    assert len(enc["input_ids"]) == len(enc["attention_mask"]) == len(enc["token_type_ids"])

    decoded = tok.decode(enc["input_ids"])
    # Full claim hypothesis MUST be preserved
    assert "Ritonavir strongly inhibits CYP3A4 metabolism." in decoded
    # Full KB marker and KB fact MUST be preserved even though prose had 400 tokens
    assert "[STRUCTURED PHARMACOLOGY KB]" in decoded
    assert "[FDA-CYP] Ritonavir is a strong clinical inhibitor of CYP3A4." in decoded
    # Early prose tokens survive, tail prose tokens are trimmed
    assert "proseword0" in decoded
    assert "proseword399" not in decoded
    # Segment IDs separate premise (0) and claim (1)
    assert enc["token_type_ids"][0] == 0
    assert enc["token_type_ids"][-1] == 1

    # Also test EncoderPairDataset & prose_only formatting helper
    p_only, k_only = format_training_example_texts(
        "kb_contrastive_exclusive", "", kb_text, MODE_PROSE_ONLY
    )
    assert k_only == ""
    assert "[FDA-CYP]" not in p_only
    assert "Ritonavir is a strong clinical inhibitor of CYP3A4." in p_only

    ds = EncoderPairDataset([(claim_text, long_prose, kb_text, 0)], tok, input_mode=MODE_PROSE_PLUS_KB, max_length=64)
    assert len(ds) == 1
    assert ds[0]["labels"] == 0
    assert len(ds[0]["input_ids"]) <= 64


def test_encoder_prediction_cache_roundtrip_and_dedup(tmp_path: Path) -> None:
    """Test #4: Append-only JSONL cache round-trips logits/probs and deduplicates repeated keys."""
    cache_file = tmp_path / "encoder_preds.jsonl"
    cache = EncoderPredictionCache(cache_file)
    assert len(cache) == 0

    k1 = make_encoder_cache_key("m1", MODE_PROSE_PLUS_KB, "curated_only", "C001", "sha_a")
    k2 = make_encoder_cache_key("m1", MODE_PROSE_PLUS_KB, "curated_only", "C002", "sha_b")

    r1 = EncoderPredictionRecord(
        cache_key=k1,
        model_variant="m1",
        backbone="stub",
        input_mode=MODE_PROSE_PLUS_KB,
        regime="curated_only",
        claim_id="C001",
        evidence_sha256="sha_a",
        logit_sup=2.5,
        logit_ins=-0.5,
        logit_con=-1.5,
        prob_sup=0.936,
        prob_ins=0.047,
        prob_con=0.017,
        latency_sec=0.012,
        timestamp="2026-12-08T00:00:00+00:00",
    )
    r2 = EncoderPredictionRecord(
        cache_key=k2,
        model_variant="m1",
        backbone="stub",
        input_mode=MODE_PROSE_PLUS_KB,
        regime="curated_only",
        claim_id="C002",
        evidence_sha256="sha_b",
        logit_sup=-1.0,
        logit_ins=0.2,
        logit_con=3.0,
        prob_sup=0.017,
        prob_ins=0.056,
        prob_con=0.927,
        latency_sec=0.015,
        timestamp="2026-12-08T00:00:01+00:00",
    )

    cache.put_many([r1, r2])
    # Re-putting r1 without overwrite must NOT duplicate the JSONL line
    cache.put(r1)
    assert len(cache) == 2
    assert len(cache_file.read_text(encoding="utf-8").splitlines()) == 2

    # Reload from disk and verify exact round-trip
    reloaded = EncoderPredictionCache(cache_file)
    assert len(reloaded) == 2
    got1 = reloaded.get(k1)
    assert got1 is not None
    assert got1.logits_tuple() == pytest.approx((2.5, -0.5, -1.5))
    assert got1.probs_tuple() == pytest.approx((0.936, 0.047, 0.017))

    # Overwrite appends updated value and dedups cleanly on reload + compact()
    r1_updated = EncoderPredictionRecord(**{**r1.to_record(), "logit_sup": 4.0})
    reloaded.put_many([r1_updated], overwrite=True)
    reloaded2 = EncoderPredictionCache(cache_file)
    assert len(reloaded2) == 2
    assert reloaded2.get(k1).logit_sup == pytest.approx(4.0)  # type: ignore[union-attr]
    assert reloaded2.compact() == 2
    assert len(cache_file.read_text(encoding="utf-8").splitlines()) == 2


def test_encoder_dry_run_enforces_zero_benchmark_drug_leakage(tmp_path: Path) -> None:
    """Test #5: Corpus loader gate passes clean non-benchmark data and blocks ID, name, & train/val leaks."""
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

    base_rows = [
        {
            "example_id": "ex1",
            "source_bucket": "fda_ddinter_pos_grounded",
            "claim_text": "Fluvoxamine inhibits CYP1A2 metabolism of Theophylline.",
            "evidence_text": "Fluvoxamine strongly inhibits CYP1A2.",
            "kb_text": "[FDA-CYP] Fluvoxamine is a strong clinical inhibitor of CYP1A2.",
            "label": "SUPPORTED",
            "drug_a_id": "DB99001",
            "drug_b_id": "DB99002",
            "drug_a": "Fluvoxamine",
            "drug_b": "Theophylline",
            "corruption_kind": "pos_prose",
            "val_split": "train",
        },
        {
            "example_id": "ex2",
            "source_bucket": "fda_ddinter_neg_refutation",
            "claim_text": "Pantoprazole increases Atovaquone exposure.",
            "evidence_text": "No clinically meaningful effect was observed.",
            "kb_text": "",
            "label": "CONTRADICTED",
            "drug_a_id": "DB99003",
            "drug_b_id": "DB99004",
            "drug_a": "Pantoprazole",
            "drug_b": "Atovaquone",
            "corruption_kind": "neg_fda",
            "val_split": "val",
        },
    ]

    # 1. Clean corpus passes
    clean_p = tmp_path / "clean.parquet"
    pd.DataFrame(base_rows).to_parquet(clean_p, index=False)
    verified = load_and_verify_training_corpus(clean_p, bench, vocab_csv)
    assert len(verified) == 2

    # 2. Test drug ID leak raises ValueError
    leak_id_rows = [dict(base_rows[0], drug_a_id="DB00003"), base_rows[1]]
    leak_id_p = tmp_path / "leak_id.parquet"
    pd.DataFrame(leak_id_rows).to_parquet(leak_id_p, index=False)
    with pytest.raises(ValueError):
        load_and_verify_training_corpus(leak_id_p, bench, vocab_csv)

    # 3. Dev drug surface name leak (synonym "Coumadin") raises ValueError
    leak_name_rows = [
        dict(base_rows[0], evidence_text="Unlike Coumadin, Fluvoxamine inhibits CYP1A2."),
        base_rows[1],
    ]
    leak_name_p = tmp_path / "leak_name.parquet"
    pd.DataFrame(leak_name_rows).to_parquet(leak_name_p, index=False)
    with pytest.raises(ValueError):
        load_and_verify_training_corpus(leak_name_p, bench, vocab_csv)

    # 4. Internal train/val drug overlap raises ValueError
    overlap_tv_rows = [base_rows[0], dict(base_rows[1], drug_a_id="DB99001")]
    overlap_p = tmp_path / "overlap_tv.parquet"
    pd.DataFrame(overlap_tv_rows).to_parquet(overlap_p, index=False)
    with pytest.raises(ValueError, match="train/val drug disjointness"):
        load_and_verify_training_corpus(overlap_p, bench, vocab_csv)


def test_scifact_evaluator_exact_macro_f1() -> None:
    """Test #6: SciFact 3-class evaluator matches hand-computed accuracy, per-class F1, macro-F1, and FFR."""
    gold = [
        "SUPPORTED",
        "SUPPORTED",
        "SUPPORTED",
        "SUPPORTED",
        "CONTRADICTED",
        "CONTRADICTED",
        "INSUFFICIENT",
        "INSUFFICIENT",
    ]
    pred = [
        "SUPPORTED",      # TP sup
        "SUPPORTED",      # TP sup
        "CONTRADICTED",   # FN sup, FP con (counts in FFR on SUP!)
        "INSUFFICIENT",   # FN sup, FP ins
        "CONTRADICTED",   # TP con
        "INSUFFICIENT",   # FN con, FP ins
        "INSUFFICIENT",   # TP ins
        "INSUFFICIENT",   # TP ins
    ]
    res = evaluate_scifact_predictions(
        gold, pred, model_id="m_test", backbone="stub", input_mode=MODE_PROSE_ONLY
    )

    # Hand-computed exact values:
    # Accuracy = 5 / 8 = 0.625
    # SUP: TP=2, FP=0, FN=2 -> P=1.0, R=0.5, F1=2/3
    # CON: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    # INS: TP=2, FP=2, FN=0 -> P=0.5, R=1.0, F1=2/3
    # Macro F1 = (2/3 + 0.5 + 2/3) / 3 = 11 / 18
    # FFR on SUP = 1 / 4 = 0.25
    assert res["n_pairs"] == 8
    assert res["accuracy"] == pytest.approx(5.0 / 8.0)
    assert res["support_precision"] == pytest.approx(1.0)
    assert res["support_f1"] == pytest.approx(2.0 / 3.0)
    assert res["contradict_precision"] == pytest.approx(0.5)
    assert res["contradict_f1"] == pytest.approx(0.5)
    assert res["nei_f1"] == pytest.approx(2.0 / 3.0)
    assert res["macro_f1"] == pytest.approx(11.0 / 18.0)
    assert res["false_flag_rate_on_support"] == pytest.approx(0.25)
