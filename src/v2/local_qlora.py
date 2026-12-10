"""Local 4-Bit QLoRA Anti-Sycophancy Verifier (`google/medgemma-4b-it`, Phase 5C, Model B).

RAM/VRAM-safe 4-bit NF4 QLoRA trainer & JSON + exact multi-token verdict log-prob predictor
targeting the Phase 3 Medical Sycophancy Paradox (`61.1%` adversarial FAR, `<= 4.0%` unseen
false-claim sensitivity on off-the-shelf `google/medgemma-4b-it`):
  - Loads cached `google/medgemma-4b-it` via `AutoModelForImageTextToText` + 4-bit NF4
    (`bnb_4bit_compute_dtype=torch.bfloat16`, `bnb_4bit_use_double_quant=True`,
    `low_cpu_mem_usage=True`, `device_map={"": 0}`).
  - Explicitly freezes `vision_tower` and `multi_modal_projector`, attaching PEFT LoRA
    (`r=16, lora_alpha=32, lora_dropout=0.05, bias="none"`) strictly to `language_model`
    projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
  - Completion-only `-100` prompt loss masking with `1.3x` sample weight on `CONTRADICTED`
    and `kb_dual_role_insufficient` examples, trained with `PagedAdamW8bit(lr=1.5e-4)`,
    gradient checkpointing (`use_reentrant=False`), `max_length=768`, `batch_size=2`,
    `grad_accum=8`, `epochs=2`, `num_workers=0`.
  - Exact full-sequence multi-token verdict log-probability scoring over
    `("supported", "insufficient", "contradicted")` after `{"verdict": "` (reusing KV cache
    from prompt prefill), paired with greedy JSON generation (`max_new_tokens=140`) for
    verbatim quote + reasoning.
  - Append-only JSONL cache (`phase5_medgemma_qlora_preds.jsonl`) that NEVER persists
    malformed JSON or failed parses.
"""

from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax as scipy_softmax
from torch.utils.data import DataLoader, Dataset

from src.extraction.atomic.json_utils import parse_json_object
from src.v2.checkers import VALID_HOLISTIC_VERDICTS
from src.v2.conformal_calibration import (
    IDX_CONTRADICTED,
    IDX_INSUFFICIENT,
    IDX_SUPPORTED,
)
from src.v2.kb_linearizer import (
    MODE_PROSE_ONLY,
    MODE_PROSE_PLUS_KB,
    VALID_AUGMENT_MODES,
)
from src.v2.local_encoder import (
    CANONICAL_ID2LABEL,
    CANONICAL_LABEL2ID,
    EMPTY_EVIDENCE_LOGITS,
    compute_val_early_stop_metrics,
    format_training_example_texts,
)
from src.v2.retrieval import cleanup_cuda, log_memory_telemetry
from src.v2.training_corpus import (
    BUCKET_KB_DUAL_ROLE,
    LABEL_CONTRADICTED,
    LABEL_INSUFFICIENT,
    LABEL_SUPPORTED,
)

# ---------------------------------------------------------------------------
# Constants & Prompt Templates (§8.2)
# ---------------------------------------------------------------------------

DEFAULT_MEDGEMMA_BACKBONE: str = "google/medgemma-4b-it"

LM_LORA_PROJECTION_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
LM_LORA_TARGET_REGEX: str = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)
FORBIDDEN_LORA_SUBSTRINGS: tuple[str, ...] = ("vision_tower", "multi_modal_projector")

# Canonical verdict strings aligned with [0: SUPPORTED, 1: INSUFFICIENT, 2: CONTRADICTED]
CANONICAL_VERDICT_STRINGS: tuple[str, str, str] = ("supported", "insufficient", "contradicted")
JSON_VERDICT_PREFIX: str = '{"verdict": "'

QLORA_SYSTEM_PROMPT_PROSE: str = (
    "You are auditing one pharmacology claim from a drug-drug interaction explanation "
    "strictly against the provided evidence. Judge ONLY from the provided text, never from "
    "prior memory.\n"
    "Decide:\n"
    '  "supported"    - the evidence explicitly states the claim (drugs, target/effect, action/direction)\n'
    '  "contradicted" - the evidence states something incompatible with the claim '
    "(opposite action/direction, negative clinical study showing no interaction, wrong enzyme/potency, or reversed perpetrator/victim)\n"
    '  "insufficient" - the evidence is silent or does not settle the claim '
    "(a drug can hold multiple roles such as substrate and inhibitor; unmentioned roles or enzymes are insufficient, not contradicted)\n"
    "Return ONLY JSON:\n"
    '{"verdict": "supported|contradicted|insufficient", "quote": "<verbatim evidence span or empty>", '
    '"reasoning": "<one concise sentence>"}'
)

QLORA_SYSTEM_PROMPT_PROSE_KB: str = (
    "You are auditing one pharmacology claim from a drug-drug interaction explanation "
    "strictly against the provided retrieved evidence and structured pharmacology KB facts. "
    "Judge ONLY from the provided blocks, never from prior memory.\n"
    "Decide:\n"
    '  "supported"    - the evidence and/or structured KB explicitly establish the claim '
    "(including valid two-hop PK/PD mechanism chains)\n"
    '  "contradicted" - the evidence and/or structured KB state something incompatible with the claim '
    "(opposite action/direction, negative clinical study showing no interaction, wrong enzyme/potency, or reversed perpetrator/victim)\n"
    '  "insufficient" - the evidence and KB do not settle the claim '
    "(a drug can hold multiple roles such as substrate and inhibitor; unmentioned roles or enzymes are insufficient, not contradicted)\n"
    "Return ONLY JSON:\n"
    '{"verdict": "supported|contradicted|insufficient", "quote": "<verbatim evidence span or empty>", '
    '"reasoning": "<one concise sentence>"}'
)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QloraTrainConfig:
    """Explicit training & inference config for Model B (§8.2, zero global state)."""

    backbone: str = DEFAULT_MEDGEMMA_BACKBONE
    input_mode: str = MODE_PROSE_PLUS_KB
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_length: int = 768
    eval_max_length: int = 1536
    max_prose_chars: int = 1500
    max_kb_chars: int = 900
    max_new_tokens: int = 140
    batch_size: int = 2
    eval_batch_size: int = 4
    grad_accum: int = 8
    epochs: int = 2
    lr: float = 1.5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    hard_sample_weight: float = 1.3
    seed: int = 42
    num_workers: int = 0
    max_parse_retries: int = 2


@dataclass(frozen=True)
class QloraInferenceTask:
    """One claim + evidence (+ optional KB) item to score with Model B."""

    claim_id: str
    claim_text: str
    prose_text: str
    kb_text: str
    regime: str
    evidence_sha256: str


@dataclass(frozen=True)
class QloraPredictionRecord:
    """Cached exact 3-class verdict log-probs, probabilities, and generated JSON justification."""

    cache_key: str
    model_variant: str
    backbone: str
    input_mode: str
    regime: str
    claim_id: str
    evidence_sha256: str
    logit_sup: float
    logit_ins: float
    logit_con: float
    prob_sup: float
    prob_ins: float
    prob_con: float
    generated_verdict: str
    quote: str
    reasoning: str
    latency_sec: float
    failed: bool = False
    timestamp: str = ""

    def logits_tuple(self) -> tuple[float, float, float]:
        return (self.logit_sup, self.logit_ins, self.logit_con)

    def probs_tuple(self) -> tuple[float, float, float]:
        return (self.prob_sup, self.prob_ins, self.prob_con)

    def to_record(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "model_variant": self.model_variant,
            "backbone": self.backbone,
            "input_mode": self.input_mode,
            "regime": self.regime,
            "claim_id": self.claim_id,
            "evidence_sha256": self.evidence_sha256,
            "logit_sup": float(self.logit_sup),
            "logit_ins": float(self.logit_ins),
            "logit_con": float(self.logit_con),
            "prob_sup": float(self.prob_sup),
            "prob_ins": float(self.prob_ins),
            "prob_con": float(self.prob_con),
            "generated_verdict": str(self.generated_verdict),
            "quote": str(self.quote),
            "reasoning": str(self.reasoning),
            "latency_sec": float(self.latency_sec),
            "failed": bool(self.failed),
            "timestamp": str(self.timestamp),
        }

    @classmethod
    def from_record(cls, rec: Mapping[str, Any]) -> QloraPredictionRecord:
        return cls(
            cache_key=str(rec["cache_key"]),
            model_variant=str(rec["model_variant"]),
            backbone=str(rec["backbone"]),
            input_mode=str(rec["input_mode"]),
            regime=str(rec["regime"]),
            claim_id=str(rec["claim_id"]),
            evidence_sha256=str(rec["evidence_sha256"]),
            logit_sup=float(rec["logit_sup"]),
            logit_ins=float(rec["logit_ins"]),
            logit_con=float(rec["logit_con"]),
            prob_sup=float(rec["prob_sup"]),
            prob_ins=float(rec["prob_ins"]),
            prob_con=float(rec["prob_con"]),
            generated_verdict=str(rec.get("generated_verdict", "")),
            quote=str(rec.get("quote", "")),
            reasoning=str(rec.get("reasoning", "")),
            latency_sec=float(rec.get("latency_sec", 0.0)),
            failed=bool(rec.get("failed", False)),
            timestamp=str(rec.get("timestamp", "")),
        )


# ---------------------------------------------------------------------------
# 1. Vision-Tower Freeze & LM-Only LoRA Module Selection (§8.2, Test #2)
# ---------------------------------------------------------------------------


def select_lm_lora_target_modules(model: nn.Module) -> list[str]:
    """Return all language-model linear projection module names, strictly excluding vision/projector."""
    selected: list[str] = []
    for name, mod in model.named_modules():
        if any(bad in name for bad in FORBIDDEN_LORA_SUBSTRINGS):
            continue
        if "language_model" not in name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in LM_LORA_PROJECTION_SUFFIXES:
            continue
        # Match both standard nn.Linear and bitsandbytes Linear4bit (which subclasses nn.Linear)
        if isinstance(mod, nn.Linear) or hasattr(mod, "weight"):
            selected.append(name)
    return selected


def freeze_vision_and_projector(model: nn.Module) -> tuple[int, int]:
    """Explicitly freeze all `vision_tower` and `multi_modal_projector` parameters.

    Returns `(n_frozen_elements, n_frozen_tensors)`.
    """
    n_elems = 0
    n_tensors = 0
    for name, param in model.named_parameters():
        if any(bad in name for bad in FORBIDDEN_LORA_SUBSTRINGS):
            param.requires_grad = False
            n_elems += int(param.numel())
            n_tensors += 1
    return n_elems, n_tensors


def assert_vision_frozen_and_lm_only_trainable(model: nn.Module) -> tuple[int, int]:
    """Hard safety gate verifying zero trainable params in vision/projector and >0 in LM."""
    trainable_lm = 0
    total_params = 0
    bad_trainable: list[str] = []
    for name, param in model.named_parameters():
        total_params += int(param.numel())
        if param.requires_grad:
            if any(bad in name for bad in FORBIDDEN_LORA_SUBSTRINGS):
                bad_trainable.append(name)
            else:
                trainable_lm += int(param.numel())
    if bad_trainable:
        raise RuntimeError(
            f"Vision/projector parameters must remain frozen, found trainable: {bad_trainable[:8]}"
        )
    if trainable_lm <= 0:
        raise RuntimeError("No trainable language_model LoRA parameters found!")
    return trainable_lm, total_params


# ---------------------------------------------------------------------------
# 2. Prompt Construction, Target JSON Synthesis & `-100` Loss Masking (§8.2)
# ---------------------------------------------------------------------------


def _clip_preserving_sentences(text: str, max_chars: int) -> str:
    clean = str(text or "").strip()
    if len(clean) <= max_chars:
        return clean
    clipped = clean[:max_chars]
    last_break = max(clipped.rfind("\n"), clipped.rfind(". "))
    if last_break >= int(max_chars * 0.5):
        return clipped[: last_break + 1].strip()
    return clipped.rstrip()


def build_qlora_messages(
    claim_text: str,
    prose_text: str,
    kb_text: str,
    *,
    input_mode: str = MODE_PROSE_PLUS_KB,
    max_prose_chars: int = 1500,
    max_kb_chars: int = 900,
) -> list[dict[str, str]]:
    """Build strict system -> user chat messages matching `prose_only` vs. `prose_plus_kb`."""
    if input_mode not in VALID_AUGMENT_MODES:
        raise ValueError(f"Unsupported input_mode {input_mode!r}")

    claim_clean = str(claim_text or "").strip()
    prose_clean = _clip_preserving_sentences(str(prose_text or ""), max_prose_chars)
    kb_clean = (
        _clip_preserving_sentences(str(kb_text or ""), max_kb_chars)
        if input_mode == MODE_PROSE_PLUS_KB
        else ""
    )

    if input_mode == MODE_PROSE_ONLY:
        sys_prompt = QLORA_SYSTEM_PROMPT_PROSE
        ev_section = prose_clean if prose_clean else "(none)"
        user_body = f"CLAIM:\n{claim_clean}\n\n[RETRIEVED EVIDENCE]\n{ev_section}"
    else:
        sys_prompt = QLORA_SYSTEM_PROMPT_PROSE_KB
        parts = [f"CLAIM:\n{claim_clean}"]
        if prose_clean:
            parts.append(f"[RETRIEVED EVIDENCE]\n{prose_clean}")
        else:
            parts.append("[RETRIEVED EVIDENCE]\n(none)")
        if kb_clean:
            parts.append(f"[STRUCTURED PHARMACOLOGY KB]\n{kb_clean}")
        user_body = "\n\n".join(parts)

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_body},
    ]


def _extract_short_verbatim_quote(
    prose_text: str,
    kb_text: str,
    claim_text: str,
    label: str,
    max_quote_chars: int = 140,
) -> str:
    """Pick a concise verbatim span from evidence/KB for training JSON targets."""
    if label == LABEL_INSUFFICIENT:
        return ""
    candidates: list[str] = []
    for block in (kb_text, prose_text):
        for raw_ln in str(block or "").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            for sent in _SENT_SPLIT_RE.split(ln):
                s = sent.strip()
                if s:
                    candidates.append(s)
    if not candidates:
        return ""
    claim_words = {
        w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", str(claim_text or ""))
    }
    best = candidates[0]
    best_overlap = -1
    for cand in candidates:
        c_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", cand)}
        overlap = len(claim_words & c_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best = cand
    if len(best) > max_quote_chars:
        best = best[: max_quote_chars - 3].rstrip() + "..."
    return best


def _deterministic_training_reasoning(
    label: str,
    source_bucket: str,
    corruption_kind: str,
) -> str:
    ck = str(corruption_kind or "").strip().lower()
    if label == LABEL_SUPPORTED:
        if "neg_fda" in ck or source_bucket == "fda_ddinter_neg_refutation":
            return "The clinical study evidence directly confirms the absence of a significant interaction."
        if "two_hop" in ck or "axis" in ck:
            return "The provided single-drug pharmacology facts jointly establish the claimed interaction mechanism."
        return "The provided evidence directly states the claimed drug, target or effect, and direction."
    if label == LABEL_CONTRADICTED:
        if "neg_fda" in ck or source_bucket == "fda_ddinter_neg_refutation":
            return "The clinical study evidence reports no clinically significant interaction, contradicting the positive claim."
        if "polarity" in ck:
            return "The evidence establishes the opposite pharmacological action polarity for this drug and target."
        if "paralog" in ck or "enzyme" in ck:
            return "The evidence assigns this metabolic role to a different enzyme than the one claimed."
        if "potency" in ck:
            return "The evidence specifies a different clinical interaction potency grade than claimed."
        if "reversal" in ck or "perpetrator" in ck:
            return "The evidence reverses the perpetrator and victim roles or contradicts the claimed causal direction."
        if "direction" in ck or "clearance" in ck:
            return "The evidence establishes the opposite exposure or clearance direction."
        return "The provided evidence directly contradicts the claim."
    # INSUFFICIENT
    if source_bucket == BUCKET_KB_DUAL_ROLE or "dual" in ck or "substrate_vs_inhibitor" in ck:
        return "A drug can hold multiple pharmacological roles; the evidence does not settle this unstated role."
    if "empty" in ck or "silent" in ck:
        return "No relevant evidence was retrieved to confirm or refute the claim."
    return "The provided evidence does not establish or refute the claimed relationship."


def build_training_target_json(
    label: str,
    claim_text: str,
    prose_text: str,
    kb_text: str,
    source_bucket: str = "",
    corruption_kind: str = "",
) -> str:
    """Render deterministic compact assistant JSON ALWAYS starting with `{"verdict": "`."""
    verdict_low = str(label).strip().lower()
    if verdict_low not in VALID_HOLISTIC_VERDICTS:
        raise ValueError(f"Unsupported label {label!r}")
    quote = _extract_short_verbatim_quote(prose_text, kb_text, claim_text, label)
    reasoning = _deterministic_training_reasoning(label, source_bucket, corruption_kind)
    # Build explicitly with exact key order so serialized string starts with JSON_VERDICT_PREFIX
    payload = {
        "verdict": verdict_low,
        "quote": quote,
        "reasoning": reasoning,
    }
    text = json.dumps(payload, ensure_ascii=False)
    if not text.startswith(JSON_VERDICT_PREFIX):
        raise RuntimeError(f"Target JSON did not start with expected prefix: {text[:40]!r}")
    return text


def compute_example_sample_weight(
    label: str,
    source_bucket: str,
    hard_sample_weight: float = 1.3,
) -> float:
    """Return `1.3x` sample weight on `CONTRADICTED` and `kb_dual_role_insufficient` (§8.2)."""
    if str(label).strip().upper() == LABEL_CONTRADICTED:
        return float(hard_sample_weight)
    if str(source_bucket).strip() == BUCKET_KB_DUAL_ROLE:
        return float(hard_sample_weight)
    return 1.0


def build_prompt_completion_example(
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    completion_text: str,
    *,
    max_length: int = 768,
    sample_weight: float = 1.0,
) -> dict[str, Any]:
    """Tokenize `(messages, completion_text)` with `-100` masking on ALL prompt tokens (Test #1).

    Guarantees:
      - `len(input_ids) == len(attention_mask) == len(labels) <= max_length`
      - Every prompt token has `label == -100`
      - Every completion token (including turn-end tokens) has `label == input_id`
      - When total length exceeds `max_length`, trims the tail of the prompt tokens so the
        completion tokens remain 100% intact.
    """
    prompt_str = tokenizer.apply_chat_template(
        list(messages), add_generation_prompt=True, tokenize=False
    )
    full_str = tokenizer.apply_chat_template(
        [*list(messages), {"role": "assistant", "content": completion_text}],
        add_generation_prompt=False,
        tokenize=False,
    )
    prompt_ids: list[int] = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    if full_str.startswith(prompt_str):
        comp_suffix = full_str[len(prompt_str) :]
        comp_ids: list[int] = list(tokenizer.encode(comp_suffix, add_special_tokens=False))
    else:
        full_ids = list(tokenizer.encode(full_str, add_special_tokens=False))
        comp_ids = full_ids[len(prompt_ids) :]

    if not comp_ids:
        raise ValueError("Completion tokenized to 0 tokens!")

    # Preserve completion intact; trim prompt tail if total length exceeds max_length
    if len(prompt_ids) + len(comp_ids) > max_length:
        if len(comp_ids) >= max_length:
            comp_ids = comp_ids[: max_length - 1]
            prompt_ids = prompt_ids[:1]
        else:
            keep_prompt = max_length - len(comp_ids)
            # Keep last 5 prompt tokens (Gemma turn markers) + front of prompt so generation header stays intact
            turn_tail = min(5, len(prompt_ids), keep_prompt)
            head_len = max(0, keep_prompt - turn_tail)
            prompt_ids = prompt_ids[:head_len] + prompt_ids[len(prompt_ids) - turn_tail :]

    input_ids = prompt_ids + comp_ids
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_ids) + list(comp_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "sample_weight": float(sample_weight),
    }


class QloraSftDataset(Dataset):
    """Pre-tokenized completion-masked SFT dataset for MedGemma QLoRA (`num_workers = 0` safe)."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: Any,
        *,
        cfg: QloraTrainConfig,
    ) -> None:
        self.examples: list[dict[str, Any]] = []
        for r in df.itertuples(index=False):
            bucket = str(r.source_bucket)
            label = str(r.label)
            p_txt, k_txt = format_training_example_texts(
                bucket, str(r.evidence_text), str(r.kb_text), cfg.input_mode
            )
            msgs = build_qlora_messages(
                str(r.claim_text),
                p_txt,
                k_txt,
                input_mode=cfg.input_mode,
                max_prose_chars=cfg.max_prose_chars,
                max_kb_chars=cfg.max_kb_chars,
            )
            target_json = build_training_target_json(
                label=label,
                claim_text=str(r.claim_text),
                prose_text=p_txt,
                kb_text=k_txt,
                source_bucket=bucket,
                corruption_kind=str(getattr(r, "corruption_kind", "")),
            )
            w = compute_example_sample_weight(label, bucket, cfg.hard_sample_weight)
            ex = build_prompt_completion_example(
                tokenizer,
                msgs,
                target_json,
                max_length=cfg.max_length,
                sample_weight=w,
            )
            self.examples.append(ex)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.examples[idx]


def make_qlora_sft_collate(pad_token_id: int):
    """Right-pad causal LM training batches cleanly with `-100` label padding."""

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bs = len(batch)
        input_ids = torch.full((bs, max_len), int(pad_token_id), dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        sample_weights = torch.ones(bs, dtype=torch.float32)

        for i, item in enumerate(batch):
            n = len(item["input_ids"])
            input_ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = torch.tensor(item["attention_mask"], dtype=torch.long)
            labels[i, :n] = torch.tensor(item["labels"], dtype=torch.long)
            sample_weights[i] = float(item.get("sample_weight", 1.0))

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "sample_weights": sample_weights,
        }

    return _collate


def compute_weighted_completion_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute memory-efficient per-sample weighted causal LM loss strictly on `labels != -100`."""
    bs = int(logits.shape[0])
    total_weighted = logits.new_zeros((), dtype=torch.float32)
    weight_denom = 0.0
    for i in range(bs):
        shift_lbl = labels[i, 1:]
        valid = shift_lbl != -100
        if not bool(valid.any()):
            continue
        # Slice ONLY valid completion tokens before casting to float32 (saves ~1.5 GiB VRAM on Gemma3!)
        valid_logits = logits[i, :-1][valid].float()
        valid_targets = shift_lbl[valid].long()
        loss_i = F.cross_entropy(valid_logits, valid_targets, reduction="mean")
        w_i = float(sample_weights[i].item())
        total_weighted = total_weighted + loss_i * w_i
        weight_denom += 1.0
    if weight_denom == 0.0:
        return total_weighted
    return total_weighted / weight_denom


# ---------------------------------------------------------------------------
# 3. Exact Multi-Token Verdict Log-Prob Scoring (§8.2, Test #3)
# ---------------------------------------------------------------------------


def resolve_and_verify_verdict_token_ids(
    tokenizer: Any,
    verdict_prefix: str = JSON_VERDICT_PREFIX,
) -> tuple[list[int], dict[str, list[int]]]:
    """Verify exact verdict tokenization and distinct first-subword IDs at load time (Test #3).

    Returns `(prefix_ids, {"supported": [...], "insufficient": [...], "contradicted": [...]})`.
    """
    prefix_ids = list(tokenizer.encode(verdict_prefix, add_special_tokens=False))
    verdict_map: dict[str, list[int]] = {}
    first_subwords: list[int] = []

    for v in CANONICAL_VERDICT_STRINGS:
        v_ids = list(tokenizer.encode(v, add_special_tokens=False))
        if not v_ids:
            raise ValueError(f"Verdict string {v!r} tokenized to empty sequence")
        combined_ids = list(tokenizer.encode(verdict_prefix + v, add_special_tokens=False))
        if combined_ids != prefix_ids + v_ids:
            # Derive exact suffix tokens relative to prefix if BPE merges at boundary
            if combined_ids[: len(prefix_ids)] != prefix_ids:
                raise ValueError(
                    f"Verdict prefix {verdict_prefix!r} merged across boundary for {v!r}: "
                    f"prefix={prefix_ids}, combined={combined_ids}"
                )
            v_ids = combined_ids[len(prefix_ids) :]
        verdict_map[v] = v_ids
        first_subwords.append(v_ids[0])

    if len(set(first_subwords)) != len(CANONICAL_VERDICT_STRINGS):
        raise ValueError(
            f"Verdict strings {CANONICAL_VERDICT_STRINGS} do not have distinct first subword IDs: "
            f"{dict(zip(CANONICAL_VERDICT_STRINGS, first_subwords))}"
        )
    return prefix_ids, verdict_map


def _crop_past_key_values(pkv: Any, target_len: int) -> bool:
    """Try to crop `past_key_values` in-place back to `target_len`. Returns True on success."""
    if pkv is None:
        return False
    crop_fn = getattr(pkv, "crop", None)
    if callable(crop_fn):
        try:
            crop_fn(int(target_len))
            return True
        except Exception:
            return False
    return False


@torch.no_grad()
def score_verdict_logprobs_batch(
    model: nn.Module,
    prefix_input_ids: torch.Tensor,
    prefix_attention_mask: torch.Tensor,
    verdict_token_ids: Mapping[str, Sequence[int]],
    *,
    use_kv_cache: bool = True,
) -> np.ndarray:
    """Compute exact full-sequence log-prob `sum_t log P(w_t | prefix, w_<t)` for all 3 verdicts.

    Args:
        model: Causal LM returning `.logits` `[B, T, V]` (and optional `.past_key_values`).
        prefix_input_ids: `[B, L]` token IDs for `prompt + '{"verdict": "'` (left-padded if batched).
        prefix_attention_mask: `[B, L]` attention mask (1 for real tokens, 0 for left padding).
        verdict_token_ids: mapping `{"supported": [...], "insufficient": [...], "contradicted": [...]}`.

    Returns:
        `np.ndarray` of shape `[B, 3]` in canonical order `[SUPPORTED, INSUFFICIENT, CONTRADICTED]`.
    """
    bs, prefix_len = prefix_input_ids.shape
    device = prefix_input_ids.device
    out_logprobs = np.zeros((bs, 3), dtype=np.float64)

    # Single prefill forward pass for the shared prompt + '{"verdict": "' prefix
    prefill = model(
        input_ids=prefix_input_ids,
        attention_mask=prefix_attention_mask,
        use_cache=use_kv_cache,
    )
    first_logp = F.log_softmax(prefill.logits[:, -1, :].float(), dim=-1)  # [B, V]
    pkv = getattr(prefill, "past_key_values", None) if use_kv_cache else None

    for cls_idx, v_name in enumerate(CANONICAL_VERDICT_STRINGS):
        toks = list(verdict_token_ids[v_name])
        total_lp = first_logp[:, toks[0]].clone()  # [B]

        if len(toks) > 1:
            cont_in = torch.tensor(toks[:-1], dtype=torch.long, device=device).unsqueeze(0).expand(bs, -1)
            cont_mask = torch.ones((bs, len(toks) - 1), dtype=prefix_attention_mask.dtype, device=device)
            full_mask = torch.cat([prefix_attention_mask, cont_mask], dim=1)

            if pkv is not None:
                step_out = model(
                    input_ids=cont_in,
                    attention_mask=full_mask,
                    past_key_values=pkv,
                    use_cache=True,
                )
                step_logits = step_out.logits  # [B, m-1, V]
                step_logp = F.log_softmax(step_logits.float(), dim=-1)
                for pos_t, target_tok in enumerate(toks[1:]):
                    total_lp = total_lp + step_logp[:, pos_t, target_tok]
                # Restore KV cache cleanly to prefix_len for the next multi-token candidate
                if not _crop_past_key_values(pkv, prefix_len):
                    pkv = None
            else:
                full_ids = torch.cat([prefix_input_ids, cont_in], dim=1)
                step_out = model(
                    input_ids=full_ids,
                    attention_mask=full_mask,
                    use_cache=False,
                )
                # Logits at positions [prefix_len .. prefix_len + m - 2] predict toks[1:]
                step_logits = step_out.logits[:, prefix_len:, :]
                step_logp = F.log_softmax(step_logits.float(), dim=-1)
                for pos_t, target_tok in enumerate(toks[1:]):
                    total_lp = total_lp + step_logp[:, pos_t, target_tok]

        out_logprobs[:, cls_idx] = total_lp.detach().cpu().numpy()

    return out_logprobs


# ---------------------------------------------------------------------------
# 4. Strict JSON Response Parser & Append-Only Cache (§8.2, Tests #4 & #5)
# ---------------------------------------------------------------------------


def parse_qlora_json_response(raw_text: str) -> tuple[str, str, str] | None:
    """Strictly parse assistant JSON into `(VERDICT_UPPER, quote, reasoning)` or None if invalid."""
    parsed = parse_json_object(raw_text)
    if not isinstance(parsed, dict):
        return None
    raw_verdict = parsed.get("verdict")
    if not isinstance(raw_verdict, str):
        return None
    verdict = raw_verdict.strip().lower()
    if verdict not in VALID_HOLISTIC_VERDICTS:
        return None
    raw_quote = parsed.get("quote", "")
    raw_reasoning = parsed.get("reasoning", "")
    if raw_quote is None:
        raw_quote = ""
    if raw_reasoning is None:
        raw_reasoning = ""
    if not isinstance(raw_quote, str) or not isinstance(raw_reasoning, str):
        return None
    return (verdict.upper(), raw_quote.strip(), raw_reasoning.strip())


def make_qlora_cache_key(
    model_variant: str,
    input_mode: str,
    regime: str,
    claim_id: str,
    evidence_sha256: str,
) -> str:
    raw = f"{model_variant}|{input_mode}|{regime}|{claim_id}|{evidence_sha256}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _record_is_cacheable(rec: QloraPredictionRecord) -> bool:
    if rec.failed:
        return False
    if rec.generated_verdict not in (LABEL_SUPPORTED, LABEL_INSUFFICIENT, LABEL_CONTRADICTED):
        return False
    vals = (
        rec.logit_sup,
        rec.logit_ins,
        rec.logit_con,
        rec.prob_sup,
        rec.prob_ins,
        rec.prob_con,
    )
    if any(not math.isfinite(float(v)) for v in vals):
        return False
    return True


class QloraPredictionCache:
    """Append-only deduplicated JSONL cache that NEVER persists malformed/failed parses."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._records: dict[str, QloraPredictionRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                item = QloraPredictionRecord.from_record(rec)
                if _record_is_cacheable(item):
                    self._records[item.cache_key] = item

    def __len__(self) -> int:
        return len(self._records)

    def get(self, cache_key: str) -> QloraPredictionRecord | None:
        return self._records.get(cache_key)

    def put(self, record: QloraPredictionRecord, *, overwrite: bool = False) -> bool:
        return self.put_many([record], overwrite=overwrite) > 0

    def put_many(
        self,
        records: Sequence[QloraPredictionRecord],
        *,
        overwrite: bool = False,
    ) -> int:
        new_items: list[QloraPredictionRecord] = []
        for rec in records:
            if not _record_is_cacheable(rec):
                continue
            if overwrite or rec.cache_key not in self._records:
                self._records[rec.cache_key] = rec
                new_items.append(rec)
        if not new_items:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for rec in new_items:
                fh.write(json.dumps(rec.to_record(), ensure_ascii=False) + "\n")
            fh.flush()
        return len(new_items)

    def compact(self) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as fh:
            for rec in self._records.values():
                fh.write(json.dumps(rec.to_record(), ensure_ascii=False) + "\n")
        return len(self._records)


# ---------------------------------------------------------------------------
# 5. Context-Managed 4-Bit NF4 QLoRA MedGemma-4B-IT Trainer & Predictor (§8.2)
# ---------------------------------------------------------------------------


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_warmup_lambda(current_step: int, warmup_steps: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    if current_step < warmup_steps:
        return float(current_step + 1) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def _map_medgemma_safetensors_key(key: str, model_param_names: set[str]) -> str:
    """Map transformers v4 MedGemma safetensors keys onto transformers v5 Gemma3 module paths."""
    if key in model_param_names:
        return key
    if key.startswith("language_model.model."):
        cand = "model.language_model." + key[len("language_model.model.") :]
        if cand in model_param_names:
            return cand
    if key.startswith("vision_tower.vision_model."):
        cand = "model.vision_tower." + key[len("vision_tower.vision_model.") :]
        if cand in model_param_names:
            return cand
    if key.startswith("multi_modal_projector."):
        cand = "model.multi_modal_projector." + key[len("multi_modal_projector.") :]
        if cand in model_param_names:
            return cand
    return key


def _load_medgemma_4bit_streaming(
    backbone: str,
    *,
    local_only: bool = True,
    hf_token: str | None = None,
) -> nn.Module:
    """Stream 4-bit NF4 MedGemma weights one tensor at a time (immune to Windows 16 GB mmap crashes).

    Follows the repo's `src/generation/local_4bit.py` streaming pattern: constructs the model on
    the meta device, swaps every `nn.Linear` (except `lm_head`/`output`) for NF4 double-quantized
    `bnb.nn.Linear4bit` (`bf16` compute), and streams each safetensors tensor via plain file reads
    directly to `cuda:0`.
    """
    import bitsandbytes as bnb
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    try:
        from transformers import AutoModelForImageTextToText as _AutoModelCls
    except ImportError:
        from transformers import AutoModelForCausalLM as _AutoModelCls

    from src.generation.local_4bit import OUTPUT_HEADS, read_safetensors

    cfg_kwargs: dict[str, Any] = {"local_files_only": local_only}
    if not local_only and hf_token:
        cfg_kwargs["token"] = hf_token
    config = AutoConfig.from_pretrained(backbone, **cfg_kwargs)

    with init_empty_weights(include_buffers=False):
        model = _AutoModelCls.from_config(config, dtype=torch.bfloat16)

    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            if type(child) is nn.Linear and full not in OUTPUT_HEADS:
                setattr(
                    parent,
                    child_name,
                    bnb.nn.Linear4bit(
                        child.in_features,
                        child.out_features,
                        bias=child.bias is not None,
                        compute_dtype=torch.bfloat16,
                        compress_statistics=True,
                        quant_type="nf4",
                        device="meta",
                    ),
                )

    modules = dict(model.named_modules())
    param_names = set(dict(model.named_parameters()).keys())
    dl_kwargs: dict[str, Any] = {
        "allow_patterns": ["*.safetensors"],
        "local_files_only": local_only,
    }
    if not local_only and hf_token:
        dl_kwargs["token"] = hf_token
    snap_root = Path(snapshot_download(backbone, **dl_kwargs))
    shards = sorted(snap_root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found for {backbone} in {snap_root}")

    for shard in shards:
        for raw_k, t in read_safetensors(shard):
            k = _map_medgemma_safetensors_key(raw_k, param_names)
            mod_name, _, pname = k.rpartition(".")
            mod = modules[mod_name]
            t_bf16 = t.to(torch.bfloat16)
            if isinstance(mod, bnb.nn.Linear4bit) and pname == "weight":
                mod.weight = bnb.nn.Params4bit(
                    t_bf16,
                    requires_grad=False,
                    quant_type="nf4",
                    compress_statistics=True,
                    blocksize=64,
                    module=mod,
                ).to("cuda:0")
            else:
                set_module_tensor_to_device(model, k, "cuda:0", value=t_bf16)
            del t, t_bf16

    if getattr(config, "tie_word_embeddings", False) or getattr(
        getattr(config, "text_config", None), "tie_word_embeddings", False
    ):
        model.tie_weights()

    for mod in model.modules():
        for b_name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type != "cuda":
                mod._buffers[b_name] = buf.to("cuda:0")

    missing = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if missing:
        raise RuntimeError(f"Streaming 4-bit load left meta parameters: {missing[:8]}")

    model.is_loaded_in_4bit = True
    model.is_quantized = True
    return model.eval()


class MedGemmaQloraVerifier:
    """Context-managed 4-bit NF4 QLoRA `google/medgemma-4b-it` verifier (Model B)."""

    def __init__(
        self,
        *,
        cfg: QloraTrainConfig | None = None,
        adapter_dir: Path | str | None = None,
        for_training: bool = False,
    ) -> None:
        self.cfg = cfg or QloraTrainConfig()
        self.adapter_dir = Path(adapter_dir) if adapter_dir is not None else None
        self.for_training = bool(for_training)
        self.tokenizer: Any = None
        self.model: Any = None
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.verdict_prefix_ids: list[int] = []
        self.verdict_token_ids: dict[str, list[int]] = {}
        self.trainable_params: int = 0
        self.total_params: int = 0

    def __enter__(self) -> MedGemmaQloraVerifier:
        self.load()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unload()

    def load(self) -> None:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoTokenizer

        hf_token = (
            os.environ.get("HF_TOKEN", "").strip()
            or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
            or None
        )
        log_memory_telemetry(f"before_load:medgemma_qlora:{self.cfg.input_mode}")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.cfg.backbone, local_files_only=True
            )
            local_only = True
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.backbone, token=hf_token)
            local_only = False

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.verdict_prefix_ids, self.verdict_token_ids = resolve_and_verify_verdict_token_ids(
            self.tokenizer, JSON_VERDICT_PREFIX
        )

        base_model = _load_medgemma_4bit_streaming(
            self.cfg.backbone, local_only=local_only, hf_token=hf_token
        )
        freeze_vision_and_projector(base_model)

        if self.adapter_dir is not None and (self.adapter_dir / "adapter_config.json").exists():
            self.model = PeftModel.from_pretrained(
                base_model, str(self.adapter_dir), is_trainable=self.for_training
            )
            freeze_vision_and_projector(self.model)
        elif self.for_training:
            base_model = prepare_model_for_kbit_training(
                base_model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
            freeze_vision_and_projector(base_model)
            lm_targets = select_lm_lora_target_modules(base_model)
            if not lm_targets:
                raise RuntimeError("select_lm_lora_target_modules found 0 language_model targets")
            lora_cfg = LoraConfig(
                r=self.cfg.lora_r,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=LM_LORA_TARGET_REGEX,
            )
            self.model = get_peft_model(base_model, lora_cfg)
            freeze_vision_and_projector(self.model)
            self.trainable_params, self.total_params = assert_vision_frozen_and_lm_only_trainable(
                self.model
            )
        else:
            self.model = base_model

        self.device = next(self.model.parameters()).device
        self.model.eval()
        log_memory_telemetry(f"after_load:medgemma_qlora:{self.cfg.input_mode}")

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        cleanup_cuda()
        log_memory_telemetry("after_unload:medgemma_qlora")

    def _prepare_prefix_batch(
        self,
        items: Sequence[tuple[str, str, str]],
        input_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Tokenize left-padded `prompt + '{"verdict": "'` batches for exact log-prob scoring."""
        prompts: list[str] = []
        prefix_prompts: list[str] = []
        for claim_text, prose_text, kb_text in items:
            msgs = build_qlora_messages(
                claim_text,
                prose_text,
                kb_text,
                input_mode=input_mode,
                max_prose_chars=self.cfg.max_prose_chars,
                max_kb_chars=self.cfg.max_kb_chars,
            )
            p_str = self.tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False
            )
            prompts.append(p_str)
            prefix_prompts.append(p_str + JSON_VERDICT_PREFIX)

        self.tokenizer.padding_side = "left"
        eff_max_len = max(int(self.cfg.max_length), int(self.cfg.eval_max_length))
        enc = self.tokenizer(
            prefix_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=eff_max_len,
            add_special_tokens=False,
        )
        # Hard guard: ensure JSON_VERDICT_PREFIX was NEVER truncated from the tail of any prompt
        if self.verdict_prefix_ids:
            n_pre = len(self.verdict_prefix_ids)
            tail = enc["input_ids"][:, -n_pre:]
            expected = torch.tensor(self.verdict_prefix_ids, dtype=tail.dtype)
            if not bool((tail == expected).all()):
                raise RuntimeError(
                    f"Eval prompt exceeded eval_max_length={eff_max_len} and truncated JSON_VERDICT_PREFIX!"
                )
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device), prompts

    @torch.no_grad()
    def predict_verdict_logprobs(
        self,
        items: Sequence[tuple[str, str, str]],
        *,
        input_mode: str | None = None,
        batch_size: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Score exact 3-class verdict log-probabilities without text generation (fast for val)."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("MedGemmaQloraVerifier must be loaded before predict_verdict_logprobs()")
        mode = input_mode or self.cfg.input_mode
        bs = int(batch_size or self.cfg.eval_batch_size)
        n = len(items)
        logits_out = np.zeros((n, 3), dtype=np.float64)
        if n == 0:
            return logits_out, 0.0

        non_empty_indices: list[int] = []
        non_empty_items: list[tuple[str, str, str]] = []
        for idx, (c_txt, p_txt, k_txt) in enumerate(items):
            p_clean = str(p_txt or "").strip()
            k_clean = str(k_txt or "").strip() if mode == MODE_PROSE_PLUS_KB else ""
            if not p_clean and not k_clean:
                logits_out[idx] = EMPTY_EVIDENCE_LOGITS
            else:
                non_empty_indices.append(idx)
                non_empty_items.append((c_txt, p_clean, k_clean))

        if not non_empty_items:
            return logits_out, 0.0

        self.model.eval()
        self.model.config.use_cache = True
        t0 = time.perf_counter()
        collected: list[np.ndarray] = []
        for start in range(0, len(non_empty_items), bs):
            chunk = non_empty_items[start : start + bs]
            in_ids, attn_mask, _ = self._prepare_prefix_batch(chunk, mode)
            lp = score_verdict_logprobs_batch(
                self.model,
                in_ids,
                attn_mask,
                self.verdict_token_ids,
                use_kv_cache=True,
            )
            collected.append(lp)
        elapsed = time.perf_counter() - t0
        stacked = np.concatenate(collected, axis=0)
        for pos, orig_idx in enumerate(non_empty_indices):
            logits_out[orig_idx] = stacked[pos]
        return logits_out, float(elapsed)

    @torch.no_grad()
    def _generate_json_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int | None = None,
    ) -> list[str]:
        self.tokenizer.padding_side = "left"
        eff_max_len = max(int(self.cfg.max_length), int(self.cfg.eval_max_length))
        enc = self.tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=eff_max_len,
            add_special_tokens=False,
        )
        in_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)
        in_len = int(in_ids.shape[1])

        out = self.model.generate(
            input_ids=in_ids,
            attention_mask=attn_mask,
            max_new_tokens=int(max_new_tokens or self.cfg.max_new_tokens),
            do_sample=False,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        texts: list[str] = []
        for i in range(len(prompts)):
            gen_ids = out[i, in_len:]
            texts.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
        return texts

    def _retry_single_json(
        self,
        claim_text: str,
        prose_text: str,
        kb_text: str,
        input_mode: str,
    ) -> tuple[str, str, str] | None:
        msgs = build_qlora_messages(
            claim_text,
            prose_text,
            kb_text,
            input_mode=input_mode,
            max_prose_chars=self.cfg.max_prose_chars,
            max_kb_chars=self.cfg.max_kb_chars,
        )
        for attempt in range(1, self.cfg.max_parse_retries + 1):
            retry_msgs = [
                msgs[0],
                {
                    "role": "user",
                    "content": (
                        f"{msgs[1]['content']}\n\n"
                        "IMPORTANT: Return ONLY one valid compact JSON object: "
                        '{"verdict": "supported|contradicted|insufficient", '
                        '"quote": "<short verbatim quote or empty>", '
                        '"reasoning": "<one short sentence>"}'
                    ),
                },
            ]
            p_str = self.tokenizer.apply_chat_template(
                retry_msgs, add_generation_prompt=True, tokenize=False
            )
            raw_list = self._generate_json_batch(
                [p_str], max_new_tokens=max(self.cfg.max_new_tokens, 200)
            )
            parsed = parse_qlora_json_response(raw_list[0])
            if parsed is not None:
                return parsed
        return None

    def predict_tasks(
        self,
        tasks: Sequence[QloraInferenceTask],
        *,
        model_variant: str,
        input_mode: str | None = None,
        cache: QloraPredictionCache | None = None,
        batch_size: int | None = None,
        ignore_cache: bool = False,
    ) -> list[QloraPredictionRecord]:
        """Score exact multi-token verdict log-probs + greedy JSON quotes with caching."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("MedGemmaQloraVerifier must be loaded before predict_tasks()")

        mode = input_mode or self.cfg.input_mode
        bs = int(batch_size or self.cfg.eval_batch_size)
        results: list[QloraPredictionRecord | None] = [None] * len(tasks)
        miss_positions: list[int] = []
        miss_keys: list[str] = []

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

        for idx, task in enumerate(tasks):
            ck = make_qlora_cache_key(
                model_variant=model_variant,
                input_mode=mode,
                regime=task.regime,
                claim_id=task.claim_id,
                evidence_sha256=task.evidence_sha256,
            )
            cached = None if ignore_cache else (cache.get(ck) if cache is not None else None)
            if cached is not None:
                results[idx] = cached
                continue

            p_clean = str(task.prose_text or "").strip()
            k_clean = str(task.kb_text or "").strip() if mode == MODE_PROSE_PLUS_KB else ""
            if not p_clean and not k_clean:
                empty_probs = scipy_softmax(np.array(EMPTY_EVIDENCE_LOGITS, dtype=np.float64))
                rec = QloraPredictionRecord(
                    cache_key=ck,
                    model_variant=model_variant,
                    backbone=self.cfg.backbone,
                    input_mode=mode,
                    regime=task.regime,
                    claim_id=task.claim_id,
                    evidence_sha256=task.evidence_sha256,
                    logit_sup=float(EMPTY_EVIDENCE_LOGITS[IDX_SUPPORTED]),
                    logit_ins=float(EMPTY_EVIDENCE_LOGITS[IDX_INSUFFICIENT]),
                    logit_con=float(EMPTY_EVIDENCE_LOGITS[IDX_CONTRADICTED]),
                    prob_sup=float(empty_probs[IDX_SUPPORTED]),
                    prob_ins=float(empty_probs[IDX_INSUFFICIENT]),
                    prob_con=float(empty_probs[IDX_CONTRADICTED]),
                    generated_verdict=LABEL_INSUFFICIENT,
                    quote="",
                    reasoning="no_evidence",
                    latency_sec=0.0,
                    failed=False,
                    timestamp=now_iso,
                )
                results[idx] = rec
                if cache is not None:
                    cache.put(rec, overwrite=ignore_cache)
            else:
                miss_positions.append(idx)
                miss_keys.append(ck)

        if not miss_positions:
            return [r for r in results if r is not None]

        self.model.eval()
        self.model.config.use_cache = True
        n_miss = len(miss_positions)
        done_count = 0

        for start in range(0, n_miss, bs):
            chunk_pos = miss_positions[start : start + bs]
            chunk_keys = miss_keys[start : start + bs]
            chunk_tasks = [tasks[p] for p in chunk_pos]
            chunk_items = [
                (
                    t.claim_text,
                    str(t.prose_text or "").strip(),
                    str(t.kb_text or "").strip() if mode == MODE_PROSE_PLUS_KB else "",
                )
                for t in chunk_tasks
            ]

            t0 = time.perf_counter()
            in_ids, attn_mask, prompts = self._prepare_prefix_batch(chunk_items, mode)
            lp_batch = score_verdict_logprobs_batch(
                self.model,
                in_ids,
                attn_mask,
                self.verdict_token_ids,
                use_kv_cache=True,
            )
            raw_texts = self._generate_json_batch(prompts)
            probs_batch = scipy_softmax(lp_batch, axis=1)
            per_lat = (time.perf_counter() - t0) / float(max(1, len(chunk_tasks)))
            ts_now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

            new_records: list[QloraPredictionRecord] = []
            for i, (pos, ck, task, raw_txt) in enumerate(
                zip(chunk_pos, chunk_keys, chunk_tasks, raw_texts)
            ):
                parsed = parse_qlora_json_response(raw_txt)
                if parsed is None:
                    parsed = self._retry_single_json(
                        task.claim_text,
                        chunk_items[i][1],
                        chunk_items[i][2],
                        mode,
                    )

                if parsed is not None:
                    gen_verdict, quote, reasoning = parsed
                    failed = False
                else:
                    gen_verdict = ""
                    quote = ""
                    reasoning = f"malformed_json: {raw_txt[:120]}"
                    failed = True

                rec = QloraPredictionRecord(
                    cache_key=ck,
                    model_variant=model_variant,
                    backbone=self.cfg.backbone,
                    input_mode=mode,
                    regime=task.regime,
                    claim_id=task.claim_id,
                    evidence_sha256=task.evidence_sha256,
                    logit_sup=float(lp_batch[i, IDX_SUPPORTED]),
                    logit_ins=float(lp_batch[i, IDX_INSUFFICIENT]),
                    logit_con=float(lp_batch[i, IDX_CONTRADICTED]),
                    prob_sup=float(probs_batch[i, IDX_SUPPORTED]),
                    prob_ins=float(probs_batch[i, IDX_INSUFFICIENT]),
                    prob_con=float(probs_batch[i, IDX_CONTRADICTED]),
                    generated_verdict=gen_verdict,
                    quote=quote,
                    reasoning=reasoning,
                    latency_sec=float(per_lat),
                    failed=failed,
                    timestamp=ts_now,
                )
                results[pos] = rec
                if not failed:
                    new_records.append(rec)

            if cache is not None and new_records:
                cache.put_many(new_records, overwrite=ignore_cache)

            done_count += len(chunk_tasks)
            if done_count % 120 == 0 or done_count == n_miss:
                print(
                    f"    [{model_variant} | {mode} | {chunk_tasks[0].regime}] "
                    f"scored {done_count}/{n_miss} misses ({per_lat:.2f}s/item)",
                    flush=True,
                )

        return [r for r in results if r is not None]

    def train_on_corpus(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        *,
        save_dir: Path | str,
    ) -> dict[str, Any]:
        """Fine-tune LM-only 4-bit QLoRA adapters strictly on zero-benchmark-drug `train_df`."""
        import bitsandbytes as bnb

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("MedGemmaQloraVerifier must be loaded before train_on_corpus()")

        _seed_everything(self.cfg.seed)
        trainable_n, total_n = assert_vision_frozen_and_lm_only_trainable(self.model)
        print(
            f"  [QLoRA] Trainable LM params: {trainable_n:,} / {total_n:,} "
            f"({100.0 * trainable_n / max(1, total_n):.3f}%); vision_tower & projector frozen.",
            flush=True,
        )

        train_ds = QloraSftDataset(train_df, self.tokenizer, cfg=self.cfg)
        val_items_infer: list[tuple[str, str, str]] = []
        val_targets: list[int] = []
        for r in val_df.itertuples(index=False):
            p_txt, k_txt = format_training_example_texts(
                str(r.source_bucket), str(r.evidence_text), str(r.kb_text), self.cfg.input_mode
            )
            val_items_infer.append((str(r.claim_text), p_txt, k_txt))
            val_targets.append(CANONICAL_LABEL2ID[str(r.label)])

        gen = torch.Generator()
        gen.manual_seed(self.cfg.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=0,
            generator=gen,
            collate_fn=make_qlora_sft_collate(int(self.tokenizer.pad_token_id)),
        )

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = bnb.optim.PagedAdamW8bit(
            trainable_params,
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

        steps_per_epoch = max(1, math.ceil(len(train_loader) / float(self.cfg.grad_accum)))
        total_steps = steps_per_epoch * self.cfg.epochs
        warmup_steps = int(round(total_steps * self.cfg.warmup_ratio))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: _cosine_warmup_lambda(step, warmup_steps, total_steps),
        )

        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_best_ctx = tempfile.TemporaryDirectory(prefix="p5c_best_adapter_")
        best_adapter_dir = Path(tmp_best_ctx.name)

        best_score = -1e9
        best_epoch = 0
        best_val_metrics: dict[str, float] = {}
        history: list[dict[str, Any]] = []

        t_train_start = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        try:
            for epoch in range(1, self.cfg.epochs + 1):
                self.model.train()
                self.model.config.use_cache = False
                optimizer.zero_grad(set_to_none=True)
                running_loss = 0.0
                n_batches = 0
                t_ep = time.perf_counter()

                for step_idx, batch in enumerate(train_loader, start=1):
                    input_ids = batch["input_ids"].to(self.device, non_blocking=False)
                    attention_mask = batch["attention_mask"].to(self.device, non_blocking=False)
                    labels = batch["labels"].to(self.device, non_blocking=False)
                    sample_weights = batch["sample_weights"].to(self.device, non_blocking=False)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )
                        loss = (
                            compute_weighted_completion_loss(out.logits, labels, sample_weights)
                            / float(self.cfg.grad_accum)
                        )

                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f"Non-finite QLoRA loss ({loss.item()}) at epoch {epoch} step {step_idx}"
                        )
                    loss.backward()
                    running_loss += float(loss.detach().item() * self.cfg.grad_accum)
                    n_batches += 1

                    if step_idx % self.cfg.grad_accum == 0 or step_idx == len(train_loader):
                        torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.max_grad_norm)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                    if step_idx % 400 == 0 or step_idx == len(train_loader):
                        elapsed_ep = time.perf_counter() - t_ep
                        vram_gb = (
                            float(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3))
                            if self.device.type == "cuda"
                            else 0.0
                        )
                        print(
                            f"    [epoch {epoch}/{self.cfg.epochs} | batch {step_idx}/{len(train_loader)}] "
                            f"avg_loss={running_loss / max(1, n_batches):.4f}, "
                            f"elapsed={elapsed_ep:.0f}s, peak_vram={vram_gb:.2f} GiB",
                            flush=True,
                        )

                avg_loss = running_loss / float(max(1, n_batches))
                val_logits, val_sec = self.predict_verdict_logprobs(
                    val_items_infer, input_mode=self.cfg.input_mode
                )
                val_m = compute_val_early_stop_metrics(val_logits, val_targets)
                ep_sec = time.perf_counter() - t_ep
                peak_vram_gb = (
                    float(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3))
                    if self.device.type == "cuda"
                    else 0.0
                )
                ep_info = {
                    "epoch": epoch,
                    "train_loss": round(avg_loss, 5),
                    "val_macro_f1": round(val_m["macro_f1"], 4),
                    "val_recall_con": round(val_m["recall_con"], 4),
                    "val_ffr_on_sup": round(val_m["ffr_on_sup"], 4),
                    "val_early_stop_score": round(val_m["early_stop_score"], 4),
                    "val_eval_sec": round(val_sec, 1),
                    "epoch_sec": round(ep_sec, 1),
                    "peak_vram_gb": round(peak_vram_gb, 2),
                }
                history.append(ep_info)
                print(f"  [epoch {epoch}/{self.cfg.epochs}] {ep_info}", flush=True)

                if val_m["early_stop_score"] > best_score:
                    best_score = val_m["early_stop_score"]
                    best_epoch = epoch
                    best_val_metrics = dict(val_m)
                    self.model.save_pretrained(best_adapter_dir)

            # Reload best epoch adapter only if an earlier epoch beat the final epoch
            if best_epoch < self.cfg.epochs and (best_adapter_dir / "adapter_config.json").exists():
                from peft import set_peft_model_state_dict
                from safetensors.torch import load_file as load_safetensors

                st_path = best_adapter_dir / "adapter_model.safetensors"
                bin_path = best_adapter_dir / "adapter_model.bin"
                if st_path.exists():
                    adapter_sd = load_safetensors(str(st_path), device="cpu")
                else:
                    adapter_sd = torch.load(bin_path, map_location="cpu", weights_only=True)
                set_peft_model_state_dict(self.model, adapter_sd)
                del adapter_sd

            try:
                self.model.gradient_checkpointing_disable()
            except Exception:
                pass
            self.model.eval()
            self.model.config.use_cache = True
            self.model.save_pretrained(out_dir)
            self.tokenizer.save_pretrained(out_dir)
        finally:
            tmp_best_ctx.cleanup()
            try:
                del optimizer, scheduler, trainable_params
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        total_sec = time.perf_counter() - t_train_start
        peak_vram_gb = (
            float(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3))
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "history": history,
            "total_train_sec": round(total_sec, 2),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "trainable_params": trainable_n,
            "total_params": total_n,
            "n_train": len(train_df),
            "n_val": len(val_df),
        }
