"""Local 3-Class Calibrated NLI Encoder (`DeBERTa-v3-Large`, Phase 5B, Model A).

Pure-PyTorch 3-class pharmacology verifier built on
`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`435M` params) with:
  - Explicit load-time verification & permutation of the 3-class linear classification head
    onto canonical class order `[0: SUPPORTED, 1: INSUFFICIENT, 2: CONTRADICTED]`.
  - KB-preserving cross-modal tokenization (`max_length = 512`) that NEVER truncates the claim
    or `[STRUCTURED PHARMACOLOGY KB]` block when retrieved prose is long.
  - Class-balanced multi-class Focal Loss (`gamma = 1.5`, inverse-sqrt class weights), `bf16`
    mixed precision, gradient checkpointing, `AdamW(lr=1.5e-5, weight_decay=0.01)`, 10% linear
    warmup + cosine decay, `batch_size = 8`, `grad_accum = 4`, `epochs = 3`, `num_workers = 0`.
  - Early stopping strictly on the corpus's drug-disjoint `val` split (`0` benchmark claims).
  - Append-only JSONL logit/probability prediction cache (`phase5_encoder_preds.jsonl`) for
    instant CPU temperature scaling, Split-Conformal sweeps, 5-fold CV calibration, and Phase 5D.
  - Sequential context-managed GPU lifecycle with `log_memory_telemetry()` & `cleanup_cuda()`.
"""

from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import math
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

from src.v2.checkers import _CORE_METRIC_COLUMNS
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
from src.v2.paths import resolve_path
from src.v2.retrieval import cleanup_cuda, log_memory_telemetry
from src.v2.training_corpus import (
    BUCKET_KB_CONTRASTIVE,
    BUCKET_KB_DUAL_ROLE,
    LABEL_CONTRADICTED,
    LABEL_INSUFFICIENT,
    LABEL_SUPPORTED,
)

# ---------------------------------------------------------------------------
# Constants & Output Schemas (§8.1, §9.2, §9.5)
# ---------------------------------------------------------------------------

DEFAULT_ENCODER_BACKBONE: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

CANONICAL_ID2LABEL: dict[int, str] = {
    IDX_SUPPORTED: LABEL_SUPPORTED,
    IDX_INSUFFICIENT: LABEL_INSUFFICIENT,
    IDX_CONTRADICTED: LABEL_CONTRADICTED,
}
CANONICAL_LABEL2ID: dict[str, int] = {v: k for k, v in CANONICAL_ID2LABEL.items()}

EMPTY_EVIDENCE_LOGITS: tuple[float, float, float] = (-10.0, 10.0, -10.0)

_KB_TAG_PREFIX_RE = re.compile(
    r"^\s*\[(?:FDA-CYP|Flockhart-CYP|ChEMBL-37|DrugBank-PK|Profile-PK|Label-PK|PD-Axis|KB)\]\s*",
    re.IGNORECASE,
)

ENCODER_EVAL_COLUMNS: tuple[str, ...] = (
    "experiment",
    "model_id",
    "backbone",
    "input_mode",
    "evidence_regime",
    "calibration_mode",
    "tau_sup",
    "tau_con",
    "temperature",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "sec_per_claim",
    "cost_usd_per_1k",
    "exam_far",
    "exam_catch",
    "scifact_macro_f1",
    "b_evidence_macro_f1",
    "b_evidence_acc",
    "b_evidence_contra_recall",
    "b_evidence_ffr",
)

SCIFACT_EVAL_COLUMNS: tuple[str, ...] = (
    "model_id",
    "backbone",
    "input_mode",
    "n_pairs",
    "accuracy",
    "macro_f1",
    "support_f1",
    "contradict_f1",
    "nei_f1",
    "support_precision",
    "contradict_precision",
    "false_flag_rate_on_support",
    "sec_per_claim",
    "cost_usd_per_1k",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncoderTrainConfig:
    """Explicit training hyperparameters for Model A (§8.1, zero global state)."""

    backbone: str = DEFAULT_ENCODER_BACKBONE
    input_mode: str = MODE_PROSE_PLUS_KB
    max_length: int = 512
    max_claim_tokens: int = 128
    max_kb_tokens: int = 200
    batch_size: int = 8
    eval_batch_size: int = 16
    grad_accum: int = 4
    epochs: int = 3
    lr: float = 1.5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    focal_gamma: float = 1.5
    seed: int = 42
    use_bf16: bool = True
    gradient_checkpointing: bool = True
    num_workers: int = 0


@dataclass(frozen=True)
class EncoderInferenceTask:
    """One claim + evidence (+ optional KB) item to score with the encoder."""

    claim_id: str
    claim_text: str
    prose_text: str
    kb_text: str
    regime: str
    evidence_sha256: str


@dataclass(frozen=True)
class EncoderPredictionRecord:
    """Cached raw 3-class logits & softmax probabilities for one item."""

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
    latency_sec: float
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
            "latency_sec": float(self.latency_sec),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_record(cls, rec: Mapping[str, Any]) -> EncoderPredictionRecord:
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
            latency_sec=float(rec.get("latency_sec", 0.0)),
            timestamp=str(rec.get("timestamp", "")),
        )


# ---------------------------------------------------------------------------
# 1. Explicit Label Mapping & Classifier Head Alignment (§8.1)
# ---------------------------------------------------------------------------


def _normalize_nli_label(name: str) -> str | None:
    s = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("entailment", "entails", "entailed", "supported", "support", "supports"):
        return LABEL_SUPPORTED
    if s in ("neutral", "neither", "insufficient", "nei", "not_enough_info", "unknown"):
        return LABEL_INSUFFICIENT
    if s in ("contradiction", "contradicts", "contradicted", "contradict", "refuted", "refutes"):
        return LABEL_CONTRADICTED
    return None


def resolve_canonical_label_permutation(label2id: Mapping[str, int]) -> tuple[int, int, int]:
    """Resolve raw NLI `label2id` onto canonical `[0: SUPPORTED, 1: INSUFFICIENT, 2: CONTRADICTED]`.

    Returns `(raw_idx_sup, raw_idx_ins, raw_idx_con)` so `aligned_logits = raw_logits[:, perm]`.
    """
    mapped: dict[str, int] = {}
    for raw_name, raw_idx in label2id.items():
        canon = _normalize_nli_label(raw_name)
        if canon is not None:
            mapped[canon] = int(raw_idx)

    missing = [lbl for lbl in (LABEL_SUPPORTED, LABEL_INSUFFICIENT, LABEL_CONTRADICTED) if lbl not in mapped]
    if missing:
        raise ValueError(
            f"Cannot map model label2id {dict(label2id)} to canonical 3-class labels; missing {missing}"
        )
    perm = (mapped[LABEL_SUPPORTED], mapped[LABEL_INSUFFICIENT], mapped[LABEL_CONTRADICTED])
    if set(perm) != {0, 1, 2}:
        raise ValueError(f"Resolved label permutation {perm} is not a bijection over {{0, 1, 2}}")
    return perm


def _find_classifier_linear(model: nn.Module) -> nn.Linear:
    """Locate the 3-class output `nn.Linear` module on a HuggingFace SequenceClassification model."""
    for attr in ("classifier", "score"):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Linear) and mod.out_features == 3:
            return mod
    head = getattr(model, "classification_head", None)
    if head is not None:
        out_proj = getattr(head, "out_proj", None)
        if isinstance(out_proj, nn.Linear) and out_proj.out_features == 3:
            return out_proj
    raise ValueError(f"Could not locate 3-class linear classification head on {type(model).__name__}")


def align_classifier_head_to_canonical(model: Any) -> tuple[int, int, int]:
    """Permute classifier weights & biases in-place onto `[0: SUPPORTED, 1: INSUFFICIENT, 2: CONTRADICTED]`.

    Also updates `model.config.id2label` and `model.config.label2id` so saving and reloading is
    idempotent (re-alignment becomes the identity permutation `(0, 1, 2)`).
    """
    raw_label2id = getattr(model.config, "label2id", None)
    if not raw_label2id:
        id2label = getattr(model.config, "id2label", None) or {}
        raw_label2id = {str(v): int(k) for k, v in id2label.items()}
    perm = resolve_canonical_label_permutation(raw_label2id)
    head = _find_classifier_linear(model)

    if perm != (0, 1, 2):
        idx = torch.tensor(list(perm), dtype=torch.long, device=head.weight.device)
        with torch.no_grad():
            head.weight.copy_(head.weight.index_select(0, idx).clone())
            if head.bias is not None:
                head.bias.copy_(head.bias.index_select(0, idx).clone())

    model.config.id2label = dict(CANONICAL_ID2LABEL)
    model.config.label2id = dict(CANONICAL_LABEL2ID)
    return perm


# ---------------------------------------------------------------------------
# 2. Focal Loss & Class Weights (§8.1)
# ---------------------------------------------------------------------------


def compute_inverse_sqrt_class_weights(
    targets: Sequence[int] | np.ndarray,
    num_classes: int = 3,
) -> torch.Tensor:
    """Compute normalized inverse-sqrt class weights `w_c = (1 / sqrt(n_c)) / mean`."""
    arr = np.asarray(targets, dtype=np.int64)
    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    inv_sqrt = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
    nonzero = inv_sqrt > 0
    if nonzero.any():
        inv_sqrt = inv_sqrt / inv_sqrt[nonzero].mean()
    else:
        inv_sqrt = np.ones(num_classes, dtype=np.float64)
    return torch.tensor(inv_sqrt, dtype=torch.float32)


class MultiClassFocalLoss(nn.Module):
    """Numerically stable multi-class Focal Loss with optional per-class alpha weights."""

    def __init__(
        self,
        gamma: float = 1.5,
        alpha: torch.Tensor | Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        self.gamma = float(gamma)
        if alpha is not None:
            alpha_t = torch.as_tensor(alpha, dtype=torch.float32)
            self.register_buffer("alpha", alpha_t)
        else:
            self.alpha: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits.float(), targets.long(), reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt).clamp(min=0.0) ** self.gamma) * ce
        if self.alpha is not None:
            alpha_t = self.alpha.to(device=logits.device, dtype=torch.float32)[targets.long()]
            focal = focal * alpha_t
        return focal.mean()


# ---------------------------------------------------------------------------
# 3. KB-Preserving Cross-Modal Tokenization & Dataset
# ---------------------------------------------------------------------------


def strip_kb_provenance_tags(kb_text: str) -> str:
    """Remove structured KB source tags (`[FDA-CYP]`, etc.) into plain English sentences."""
    lines = [ln.strip() for ln in str(kb_text or "").splitlines() if ln.strip()]
    cleaned = [_KB_TAG_PREFIX_RE.sub("", ln).strip() for ln in lines]
    return " ".join(s for s in cleaned if s)


def format_training_example_texts(
    source_bucket: str,
    evidence_text: str,
    kb_text: str,
    input_mode: str,
) -> tuple[str, str]:
    """Map one corpus row into `(prose_text, kb_text)` for `prose_only` vs. `prose_plus_kb`.

    In `prose_plus_kb`: preserves both `evidence_text` and provenance-tagged `kb_text`.
    In `prose_only`: uses pure prose on prose-grounded/SciFact buckets and converts synthetic
    KB-contrastive / dual-role facts into plain tag-free prose so both models train on identical
    grounded supervision while strictly ablating structured cross-modal KB input at train & test.
    """
    if input_mode not in VALID_AUGMENT_MODES:
        raise ValueError(f"Unsupported input_mode {input_mode!r}; expected {sorted(VALID_AUGMENT_MODES)}")
    prose = str(evidence_text or "").strip()
    kb = str(kb_text or "").strip()
    if input_mode == MODE_PROSE_PLUS_KB:
        return prose, kb
    if source_bucket in (BUCKET_KB_CONTRASTIVE, BUCKET_KB_DUAL_ROLE):
        plain_kb = strip_kb_provenance_tags(kb)
        if prose and plain_kb:
            return f"{prose} {plain_kb}", ""
        return prose or plain_kb, ""
    return prose, ""


def _resolve_special_token_ids(tokenizer: Any) -> tuple[int, int, int]:
    cls_id = getattr(tokenizer, "cls_token_id", None)
    if cls_id is None:
        cls_id = getattr(tokenizer, "bos_token_id", 1)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if sep_id is None:
        sep_id = getattr(tokenizer, "eos_token_id", 2)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0
    return int(cls_id), int(sep_id), int(pad_id)


def encode_claim_evidence_preserving_kb(
    tokenizer: Any,
    claim_text: str,
    prose_text: str,
    kb_text: str,
    *,
    input_mode: str = MODE_PROSE_PLUS_KB,
    max_length: int = 512,
    max_claim_tokens: int = 128,
    max_kb_tokens: int = 200,
) -> dict[str, list[int]]:
    """Tokenize `(evidence, claim)` <= `max_length` while ALWAYS preserving claim and KB tokens.

    When `prose_text` is long, only the tail of the prose block is truncated so that:
      1. The full claim hypothesis (`<= max_claim_tokens`) is always intact in segment 1.
      2. The full `[STRUCTURED PHARMACOLOGY KB]` block (`<= max_kb_tokens`) is always intact at
         the end of segment 0 in `prose_plus_kb` mode.
    """
    if input_mode not in VALID_AUGMENT_MODES:
        raise ValueError(f"Unsupported input_mode {input_mode!r}")

    cls_id, sep_id, _ = _resolve_special_token_ids(tokenizer)
    claim_clean = str(claim_text or "").strip()
    prose_clean = str(prose_text or "").strip()
    kb_clean = str(kb_text or "").strip()

    claim_cap = min(max_claim_tokens, max(16, max_length - 3))
    claim_ids: list[int] = list(tokenizer.encode(claim_clean, add_special_tokens=False))[:claim_cap]
    ev_budget = max(0, max_length - len(claim_ids) - 3)

    if input_mode == MODE_PROSE_ONLY:
        ev_ids = (
            list(tokenizer.encode(prose_clean, add_special_tokens=False))[:ev_budget]
            if prose_clean and ev_budget > 0
            else []
        )
    else:
        if prose_clean and kb_clean:
            kb_block = f"\n[STRUCTURED PHARMACOLOGY KB]\n{kb_clean}"
            kb_cap = min(max_kb_tokens, ev_budget)
            kb_ids = list(tokenizer.encode(kb_block, add_special_tokens=False))[:kb_cap]
            prose_budget = max(0, ev_budget - len(kb_ids))
            prose_block = f"[RETRIEVED EVIDENCE]\n{prose_clean}"
            prose_ids = (
                list(tokenizer.encode(prose_block, add_special_tokens=False))[:prose_budget]
                if prose_budget > 0
                else []
            )
            ev_ids = prose_ids + kb_ids
        elif prose_clean:
            prose_block = f"[RETRIEVED EVIDENCE]\n{prose_clean}"
            ev_ids = list(tokenizer.encode(prose_block, add_special_tokens=False))[:ev_budget]
        elif kb_clean:
            kb_block = f"[STRUCTURED PHARMACOLOGY KB]\n{kb_clean}"
            ev_ids = list(tokenizer.encode(kb_block, add_special_tokens=False))[:ev_budget]
        else:
            ev_ids = []

    input_ids = [cls_id, *ev_ids, sep_id, *claim_ids, sep_id]
    attention_mask = [1] * len(input_ids)
    token_type_ids = [0] * (len(ev_ids) + 2) + [1] * (len(claim_ids) + 1)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
    }


class EncoderPairDataset(Dataset):
    """Lightweight pre-tokenized dataset preserving claim & KB under `max_length`."""

    def __init__(
        self,
        items: Sequence[tuple[str, str, str, int | None]],
        tokenizer: Any,
        *,
        input_mode: str = MODE_PROSE_PLUS_KB,
        max_length: int = 512,
        max_claim_tokens: int = 128,
        max_kb_tokens: int = 200,
    ) -> None:
        self.encoded: list[dict[str, Any]] = []
        for claim_text, prose_text, kb_text, label_id in items:
            enc = encode_claim_evidence_preserving_kb(
                tokenizer,
                claim_text,
                prose_text,
                kb_text,
                input_mode=input_mode,
                max_length=max_length,
                max_claim_tokens=max_claim_tokens,
                max_kb_tokens=max_kb_tokens,
            )
            if label_id is not None:
                enc["labels"] = int(label_id)
            self.encoded.append(enc)

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.encoded[idx]


def make_dynamic_pad_collate(pad_token_id: int):
    """Dynamic batch padding collator (keeps RAM/VRAM minimal, `num_workers = 0` safe)."""

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        token_type_ids = torch.zeros((bs, max_len), dtype=torch.long)
        has_labels = "labels" in batch[0]
        labels = torch.zeros(bs, dtype=torch.long) if has_labels else None

        for i, item in enumerate(batch):
            n = len(item["input_ids"])
            input_ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = torch.tensor(item["attention_mask"], dtype=torch.long)
            token_type_ids[i, :n] = torch.tensor(item["token_type_ids"], dtype=torch.long)
            if labels is not None:
                labels[i] = int(item["labels"])

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        if labels is not None:
            out["labels"] = labels
        return out

    return _collate


# ---------------------------------------------------------------------------
# 4. Append-Only JSONL Logit/Probability Cache
# ---------------------------------------------------------------------------


def compute_text_sha256(prose_text: str, kb_text: str, input_mode: str) -> str:
    """Deterministic short SHA-256 hash of effective model evidence input."""
    payload = f"{input_mode}||{prose_text.strip()}||{kb_text.strip() if input_mode == MODE_PROSE_PLUS_KB else ''}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def make_encoder_cache_key(
    model_variant: str,
    input_mode: str,
    regime: str,
    claim_id: str,
    evidence_sha256: str,
) -> str:
    raw = f"{model_variant}|{input_mode}|{regime}|{claim_id}|{evidence_sha256}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class EncoderPredictionCache:
    """Append-only deduplicated JSONL cache for encoder 3-class logits and probabilities."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._records: dict[str, EncoderPredictionRecord] = {}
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
                item = EncoderPredictionRecord.from_record(rec)
                # Deduplicate on load (last entry wins if appended twice)
                self._records[item.cache_key] = item

    def __len__(self) -> int:
        return len(self._records)

    def get(self, cache_key: str) -> EncoderPredictionRecord | None:
        return self._records.get(cache_key)

    def put(self, record: EncoderPredictionRecord) -> None:
        self.put_many([record])

    def put_many(self, records: Sequence[EncoderPredictionRecord], *, overwrite: bool = False) -> None:
        new_items: list[EncoderPredictionRecord] = []
        for rec in records:
            if overwrite or rec.cache_key not in self._records:
                self._records[rec.cache_key] = rec
                new_items.append(rec)
        if not new_items:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for rec in new_items:
                fh.write(json.dumps(rec.to_record(), ensure_ascii=False) + "\n")

    def compact(self) -> int:
        """Rewrite JSONL file cleanly with one unique line per cache key."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as fh:
            for rec in self._records.values():
                fh.write(json.dumps(rec.to_record(), ensure_ascii=False) + "\n")
        return len(self._records)


# ---------------------------------------------------------------------------
# 5. Validation, SciFact & B_evidence Evaluators (§8.1, §9.5)
# ---------------------------------------------------------------------------


def _safe_f1_prec_rec(y_true: np.ndarray, y_pred: np.ndarray, cls_idx: int) -> tuple[float, float, float]:
    tp = int(((y_true == cls_idx) & (y_pred == cls_idx)).sum())
    fp = int(((y_true != cls_idx) & (y_pred == cls_idx)).sum())
    fn = int(((y_true == cls_idx) & (y_pred != cls_idx)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return float(f1), float(prec), float(rec)


def compute_val_early_stop_metrics(
    logits: np.ndarray | Sequence[Sequence[float]],
    targets: np.ndarray | Sequence[int],
) -> dict[str, float]:
    """Compute corpus-val early-stopping score (§8.1): `0.5*MacroF1 + 0.5*(Recall_CON - 2*FFR_on_SUP)`."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if len(y) == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "f1_sup": 0.0,
            "f1_ins": 0.0,
            "f1_con": 0.0,
            "recall_con": 0.0,
            "ffr_on_sup": 0.0,
            "early_stop_score": 0.0,
        }
    preds = np.argmax(z, axis=1)
    acc = float((preds == y).mean())
    f1_sup, _, _ = _safe_f1_prec_rec(y, preds, IDX_SUPPORTED)
    f1_ins, _, _ = _safe_f1_prec_rec(y, preds, IDX_INSUFFICIENT)
    f1_con, _, rec_con = _safe_f1_prec_rec(y, preds, IDX_CONTRADICTED)
    macro_f1 = (f1_sup + f1_ins + f1_con) / 3.0
    n_sup = int((y == IDX_SUPPORTED).sum())
    ffr_on_sup = float(((y == IDX_SUPPORTED) & (preds == IDX_CONTRADICTED)).sum() / n_sup) if n_sup > 0 else 0.0
    score = 0.5 * macro_f1 + 0.5 * (rec_con - 2.0 * ffr_on_sup)
    return {
        "accuracy": acc,
        "macro_f1": float(macro_f1),
        "f1_sup": f1_sup,
        "f1_ins": f1_ins,
        "f1_con": f1_con,
        "recall_con": rec_con,
        "ffr_on_sup": ffr_on_sup,
        "early_stop_score": float(score),
    }


def _norm_3class_str(lbl: str) -> int:
    canon = _normalize_nli_label(lbl)
    if canon is None:
        raise ValueError(f"Unrecognized 3-class label: {lbl!r}")
    return CANONICAL_LABEL2ID[canon]


def evaluate_scifact_predictions(
    gold_labels: Sequence[str],
    pred_labels: Sequence[str],
    *,
    model_id: str = "",
    backbone: str = "",
    input_mode: str = MODE_PROSE_ONLY,
    sec_per_claim: float = 0.0,
    cost_usd_per_1k: float = 0.0,
) -> dict[str, Any]:
    """Compute exact 3-class metrics on external `SciFact claims_dev.jsonl` (`340` pairs, §9.5)."""
    if len(gold_labels) != len(pred_labels):
        raise ValueError("gold_labels and pred_labels must have identical length")
    n = len(gold_labels)
    y_true = np.array([_norm_3class_str(x) for x in gold_labels], dtype=np.int64)
    y_pred = np.array([_norm_3class_str(x) for x in pred_labels], dtype=np.int64)

    acc = float((y_true == y_pred).mean()) if n > 0 else 0.0
    sup_f1, sup_prec, _ = _safe_f1_prec_rec(y_true, y_pred, IDX_SUPPORTED)
    nei_f1, _, _ = _safe_f1_prec_rec(y_true, y_pred, IDX_INSUFFICIENT)
    con_f1, con_prec, con_rec = _safe_f1_prec_rec(y_true, y_pred, IDX_CONTRADICTED)
    macro_f1 = (sup_f1 + nei_f1 + con_f1) / 3.0
    n_sup = int((y_true == IDX_SUPPORTED).sum())
    ffr_on_sup = float(((y_true == IDX_SUPPORTED) & (y_pred == IDX_CONTRADICTED)).sum() / n_sup) if n_sup > 0 else 0.0
    return {
        "model_id": model_id,
        "backbone": backbone,
        "input_mode": input_mode,
        "n_pairs": n,
        "accuracy": acc,
        "macro_f1": float(macro_f1),
        "support_f1": sup_f1,
        "contradict_f1": con_f1,
        "nei_f1": nei_f1,
        "support_precision": sup_prec,
        "contradict_precision": con_prec,
        "contradict_recall": con_rec,
        "false_flag_rate_on_support": ffr_on_sup,
        "sec_per_claim": float(sec_per_claim),
        "cost_usd_per_1k": float(cost_usd_per_1k),
    }


def load_b_evidence_diagnostic(config_path: Path | str | None = None) -> pd.DataFrame:
    """Load Dev `B_evidence` human sentence-entailment diagnostic (`67` non-UNSURE pairs)."""
    src_path = resolve_path("gold", "phase_d_expert_xlsx", config_path)
    if src_path.suffix.lower() == ".csv":
        raw = pd.read_csv(src_path)
    else:
        raw = pd.read_excel(src_path, sheet_name="B_evidence")
    lbl_map = {
        "SUPPORTS": LABEL_SUPPORTED,
        "CONTRADICTS": LABEL_CONTRADICTED,
        "NEITHER": LABEL_INSUFFICIENT,
    }
    rows: list[dict[str, str]] = []
    for r in raw.itertuples(index=False):
        raw_lbl = str(getattr(r, "label", "")).strip().upper()
        if raw_lbl not in lbl_map:
            continue
        rows.append(
            {
                "item_id": str(getattr(r, "item_id", "")).strip(),
                "claim_text": str(getattr(r, "claim", "")).strip(),
                "evidence_text": str(getattr(r, "evidence_sentence", "")).strip(),
                "label": lbl_map[raw_lbl],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Pure-PyTorch DeBERTa-v3-Large Trainer & Inference Wrapper (§8.1)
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


class DebertaNliVerifier:
    """Context-managed pure-PyTorch 3-class `DeBERTa-v3-Large` verifier (Model A)."""

    def __init__(
        self,
        model_path_or_id: str | Path = DEFAULT_ENCODER_BACKBONE,
        *,
        cfg: EncoderTrainConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.model_path_or_id = str(model_path_or_id)
        self.cfg = cfg or EncoderTrainConfig(backbone=self.model_path_or_id)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer: Any = None
        self.model: Any = None
        self.label_permutation: tuple[int, int, int] = (0, 1, 2)

    def __enter__(self) -> DebertaNliVerifier:
        self.load()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unload()

    def load(self) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        log_memory_telemetry(f"before_load:{Path(self.model_path_or_id).name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path_or_id)
        # Always load fp32 master weights even if upstream config.json specifies float16
        # (prevents AdamW fp16 gradient overflow while keeping forward/backward in bf16 autocast).
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path_or_id,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        self.label_permutation = align_classifier_head_to_canonical(self.model)
        self.model.to(self.device)
        self.model.eval()
        log_memory_telemetry(f"after_load:{Path(self.model_path_or_id).name}")

    def unload(self) -> None:
        if self.model is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        cleanup_cuda()
        log_memory_telemetry("after_unload:deberta")

    def _amp_enabled(self) -> bool:
        return bool(
            self.cfg.use_bf16
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )

    @torch.no_grad()
    def predict_logits(
        self,
        items: Sequence[tuple[str, str, str]],
        *,
        input_mode: str | None = None,
        batch_size: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Run batched inference on `(claim_text, prose_text, kb_text)` tuples.

        Returns `(logits [N, 3], total_elapsed_sec)`. Items where both effective prose and KB
        are completely empty receive deterministic `EMPTY_EVIDENCE_LOGITS` (`INSUFFICIENT`).
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("DebertaNliVerifier must be loaded before predict_logits()")

        mode = input_mode or self.cfg.input_mode
        bs = batch_size or self.cfg.eval_batch_size
        n = len(items)
        logits_out = np.zeros((n, 3), dtype=np.float64)
        if n == 0:
            return logits_out, 0.0

        non_empty_indices: list[int] = []
        non_empty_payload: list[tuple[str, str, str, int | None]] = []
        for idx, (claim_text, prose_text, kb_text) in enumerate(items):
            p_clean = str(prose_text or "").strip()
            k_clean = str(kb_text or "").strip() if mode == MODE_PROSE_PLUS_KB else ""
            if not p_clean and not k_clean:
                logits_out[idx] = EMPTY_EVIDENCE_LOGITS
            else:
                non_empty_indices.append(idx)
                non_empty_payload.append((claim_text, p_clean, k_clean, None))

        if not non_empty_payload:
            return logits_out, 0.0

        ds = EncoderPairDataset(
            non_empty_payload,
            self.tokenizer,
            input_mode=mode,
            max_length=self.cfg.max_length,
            max_claim_tokens=self.cfg.max_claim_tokens,
            max_kb_tokens=self.cfg.max_kb_tokens,
        )
        _, _, pad_id = _resolve_special_token_ids(self.tokenizer)
        loader = DataLoader(
            ds,
            batch_size=bs,
            shuffle=False,
            num_workers=0,
            collate_fn=make_dynamic_pad_collate(pad_id),
        )

        self.model.eval()
        amp = self._amp_enabled()
        collected: list[np.ndarray] = []
        t0 = time.perf_counter()
        for batch in loader:
            batch_gpu = {k: v.to(self.device, non_blocking=False) for k, v in batch.items()}
            if amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = self.model(**batch_gpu)
            else:
                out = self.model(**batch_gpu)
            collected.append(out.logits.detach().float().cpu().numpy())
        elapsed = time.perf_counter() - t0

        stacked = np.concatenate(collected, axis=0)
        for pos, orig_idx in enumerate(non_empty_indices):
            logits_out[orig_idx] = stacked[pos]
        return logits_out, float(elapsed)

    def predict_tasks(
        self,
        tasks: Sequence[EncoderInferenceTask],
        *,
        model_variant: str,
        input_mode: str | None = None,
        cache: EncoderPredictionCache | None = None,
        batch_size: int | None = None,
        ignore_cache: bool = False,
    ) -> list[EncoderPredictionRecord]:
        """Score tasks using append-only JSONL cache, executing GPU inference only on misses."""
        mode = input_mode or self.cfg.input_mode
        results: list[EncoderPredictionRecord | None] = [None] * len(tasks)
        miss_positions: list[int] = []
        miss_items: list[tuple[str, str, str]] = []
        miss_keys: list[str] = []

        for idx, task in enumerate(tasks):
            ck = make_encoder_cache_key(
                model_variant=model_variant,
                input_mode=mode,
                regime=task.regime,
                claim_id=task.claim_id,
                evidence_sha256=task.evidence_sha256,
            )
            cached = None if ignore_cache else (cache.get(ck) if cache is not None else None)
            if cached is not None:
                results[idx] = cached
            else:
                miss_positions.append(idx)
                miss_items.append((task.claim_text, task.prose_text, task.kb_text))
                miss_keys.append(ck)

        if miss_items:
            logits, elapsed = self.predict_logits(miss_items, input_mode=mode, batch_size=batch_size)
            probs = scipy_softmax(logits, axis=1)
            per_item_lat = elapsed / float(max(1, len(miss_items)))
            now_iso = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            new_records: list[EncoderPredictionRecord] = []
            for m_i, pos in enumerate(miss_positions):
                task = tasks[pos]
                rec = EncoderPredictionRecord(
                    cache_key=miss_keys[m_i],
                    model_variant=model_variant,
                    backbone=self.cfg.backbone,
                    input_mode=mode,
                    regime=task.regime,
                    claim_id=task.claim_id,
                    evidence_sha256=task.evidence_sha256,
                    logit_sup=float(logits[m_i, IDX_SUPPORTED]),
                    logit_ins=float(logits[m_i, IDX_INSUFFICIENT]),
                    logit_con=float(logits[m_i, IDX_CONTRADICTED]),
                    prob_sup=float(probs[m_i, IDX_SUPPORTED]),
                    prob_ins=float(probs[m_i, IDX_INSUFFICIENT]),
                    prob_con=float(probs[m_i, IDX_CONTRADICTED]),
                    latency_sec=float(per_item_lat),
                    timestamp=now_iso,
                )
                results[pos] = rec
                new_records.append(rec)
            if cache is not None:
                cache.put_many(new_records, overwrite=ignore_cache)

        return [r for r in results if r is not None]

    def train_on_corpus(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        *,
        save_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Fine-tune on strictly zero-benchmark-drug `train_df` with early stopping on `val_df`."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("DebertaNliVerifier must be loaded before train_on_corpus()")

        _seed_everything(self.cfg.seed)
        mode = self.cfg.input_mode

        train_items: list[tuple[str, str, str, int | None]] = []
        train_targets: list[int] = []
        for r in train_df.itertuples(index=False):
            p_txt, k_txt = format_training_example_texts(
                str(r.source_bucket), str(r.evidence_text), str(r.kb_text), mode
            )
            lbl = CANONICAL_LABEL2ID[str(r.label)]
            train_items.append((str(r.claim_text), p_txt, k_txt, lbl))
            train_targets.append(lbl)

        val_items_infer: list[tuple[str, str, str]] = []
        val_targets: list[int] = []
        for r in val_df.itertuples(index=False):
            p_txt, k_txt = format_training_example_texts(
                str(r.source_bucket), str(r.evidence_text), str(r.kb_text), mode
            )
            val_items_infer.append((str(r.claim_text), p_txt, k_txt))
            val_targets.append(CANONICAL_LABEL2ID[str(r.label)])

        train_ds = EncoderPairDataset(
            train_items,
            self.tokenizer,
            input_mode=mode,
            max_length=self.cfg.max_length,
            max_claim_tokens=self.cfg.max_claim_tokens,
            max_kb_tokens=self.cfg.max_kb_tokens,
        )
        _, _, pad_id = _resolve_special_token_ids(self.tokenizer)
        gen = torch.Generator()
        gen.manual_seed(self.cfg.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=0,
            generator=gen,
            collate_fn=make_dynamic_pad_collate(pad_id),
        )

        if self.cfg.gradient_checkpointing:
            try:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.model.gradient_checkpointing_enable()

        class_weights = compute_inverse_sqrt_class_weights(train_targets, num_classes=3)
        criterion = MultiClassFocalLoss(gamma=self.cfg.focal_gamma, alpha=class_weights).to(self.device)

        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight")
        param_groups = [
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if p.requires_grad and not any(nd in n for nd in no_decay)
                ],
                "weight_decay": self.cfg.weight_decay,
            },
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if p.requires_grad and any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=self.cfg.lr)

        steps_per_epoch = max(1, math.ceil(len(train_loader) / float(self.cfg.grad_accum)))
        total_steps = steps_per_epoch * self.cfg.epochs
        warmup_steps = int(round(total_steps * self.cfg.warmup_ratio))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: _cosine_warmup_lambda(step, warmup_steps, total_steps),
        )

        amp = self._amp_enabled()
        best_score = -1e9
        best_epoch = 0
        best_val_metrics: dict[str, float] = {}
        history: list[dict[str, Any]] = []

        # Save best checkpoint on disk (temp file or target save_dir) to avoid duplicating weights in 16 GB RAM
        tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="p5b_best_") if save_dir is None else None
        ckpt_dir = Path(save_dir) if save_dir is not None else Path(tmp_dir_ctx.name)  # type: ignore[union-attr]
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_weights_path = ckpt_dir / "_best_state_dict.pt"

        t_train_start = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        try:
            for epoch in range(1, self.cfg.epochs + 1):
                self.model.train()
                optimizer.zero_grad(set_to_none=True)
                running_loss = 0.0
                n_batches = 0
                t_ep = time.perf_counter()

                for step_idx, batch in enumerate(train_loader, start=1):
                    labels = batch.pop("labels").to(self.device, non_blocking=False)
                    batch_gpu = {k: v.to(self.device, non_blocking=False) for k, v in batch.items()}

                    if amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits = self.model(**batch_gpu).logits
                            loss = criterion(logits, labels) / float(self.cfg.grad_accum)
                    else:
                        logits = self.model(**batch_gpu).logits
                        loss = criterion(logits, labels) / float(self.cfg.grad_accum)

                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f"Non-finite training loss ({loss.item()}) at epoch {epoch} step {step_idx}"
                        )
                    loss.backward()
                    running_loss += float(loss.detach().item() * self.cfg.grad_accum)
                    n_batches += 1

                    if step_idx % self.cfg.grad_accum == 0 or step_idx == len(train_loader):
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                avg_loss = running_loss / float(max(1, n_batches))
                val_logits, _ = self.predict_logits(val_items_infer, input_mode=mode)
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
                    "epoch_sec": round(ep_sec, 1),
                    "peak_vram_gb": round(peak_vram_gb, 2),
                }
                history.append(ep_info)
                print(f"  [epoch {epoch}/{self.cfg.epochs}] {ep_info}", flush=True)

                if val_m["early_stop_score"] > best_score:
                    best_score = val_m["early_stop_score"]
                    best_epoch = epoch
                    best_val_metrics = dict(val_m)
                    torch.save(
                        {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                        best_weights_path,
                    )

            # Reload best epoch weights
            if best_weights_path.exists():
                state = torch.load(best_weights_path, map_location="cpu", weights_only=True)
                self.model.load_state_dict(state)
                del state
                best_weights_path.unlink(missing_ok=True)

            if self.cfg.gradient_checkpointing:
                try:
                    self.model.gradient_checkpointing_disable()
                except Exception:
                    pass
            self.model.eval()

            if save_dir is not None:
                self.model.save_pretrained(ckpt_dir)
                self.tokenizer.save_pretrained(ckpt_dir)
        finally:
            if tmp_dir_ctx is not None:
                tmp_dir_ctx.cleanup()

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
            "n_train": len(train_df),
            "n_val": len(val_df),
            "class_weights": [round(float(x), 4) for x in class_weights.tolist()],
        }
