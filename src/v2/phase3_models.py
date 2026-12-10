"""Phase 3 local neural comparators: native PyTorch AlignScore-large & MedGemma-4B Judge (v2).

Design guarantees:
  - AlignScore-large (`355M`, `yzha/AlignScore/AlignScore-large.ckpt`) runs via native PyTorch +
    `transformers` (`roberta-large` + `bin_layer`/`tri_layer`/`reg_layer`) with ZERO dependency on
    the legacy `alignscore` package, preserving `torch 2.11+cu128` / `transformers 5.13.0`.
  - Exact Zha et al. (ACL 2023) `nli_sp` chunking (`<= 350` words) and max-over-chunks /
    mean-over-claim-sentences aggregation, plus `p_contra` diagnostic stored in `reasoning` JSON.
  - MedGemma-4B supports both `--backend transformers` (4-bit NF4 `google/medgemma-4b-it`) and
    `--backend ollama` (`hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M` via local HTTP API), in both
    evidence-grounded (`medgemma_4b_holistic`) and closed-book (`medgemma_4b_closed_book`) modes.
  - Sequential GPU lifecycles via context managers with `cleanup_cuda()` and RAM/VRAM telemetry.
  - Malformed JSON / failed calls are retried up to 2x and NEVER cached.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import requests

from src.extraction.atomic.json_utils import parse_json_object
from src.v2.checkers import (
    B1_HOLISTIC_PROMPT,
    VALID_HOLISTIC_VERDICTS,
    CheckerResult,
    CheckerTask,
    build_holistic_messages,
    empty_pack_result,
    get_checker_spec,
    make_checker_cache_key,
    parse_holistic_response,
)
from src.v2.retrieval import cleanup_cuda, log_memory_telemetry

ALIGNSCORE_HF_REPO = "yzha/AlignScore"
ALIGNSCORE_CKPT_FILENAME = "AlignScore-large.ckpt"
ALIGNSCORE_BASE_MODEL = "roberta-large"
ALIGNSCORE_MAX_CHUNK_WORDS = 350
ALIGNSCORE_MAX_LENGTH = 512

DEFAULT_MEDGEMMA_HF_MODEL = "google/medgemma-4b-it"
DEFAULT_MEDGEMMA_OLLAMA_MODEL = "hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
CLOSED_BOOK_EVIDENCE_SHA256 = "closed_book_none"

B2_CLOSED_BOOK_PROMPT = """You are a clinical pharmacology expert checking one claim from a drug-drug interaction explanation using your own medical knowledge.
Decide:
  "supported"    - the pharmacological claim is medically true
  "contradicted" - the pharmacological claim is medically false
  "insufficient" - you are uncertain or the claim is too ambiguous to judge
Return ONLY JSON:
{"verdict": "supported|contradicted|insufficient", "reasoning": "<one sentence>"}"""

_SENT_SPLIT_FALLBACK_RE = re.compile(r"(?<=[.!?])\s+")
_ALLOWED_ALIGNSCORE_BUFFER_KEYS: frozenset[str] = frozenset(
    {
        "base_model.embeddings.position_ids",
        "embeddings.position_ids",
    }
)
# Auxiliary masked-LM head present in AlignScore Lightning checkpoints (pre-training only, unused in nli_sp).
_ALLOWED_ALIGNSCORE_MLM_KEYS: frozenset[str] = frozenset(
    {
        "mlm_head.bias",
        "mlm_head.dense.weight",
        "mlm_head.dense.bias",
        "mlm_head.layer_norm.weight",
        "mlm_head.layer_norm.bias",
        "mlm_head.decoder.weight",
        "mlm_head.decoder.bias",
    }
)


# ---------------------------------------------------------------------------
# 1. AlignScore-large pure helpers & native PyTorch runner (§4)
# ---------------------------------------------------------------------------


def _sent_tokenize(text: str) -> list[str]:
    clean = str(text or "").strip()
    if not clean:
        return []
    try:
        import nltk

        sents = [s.strip() for s in nltk.sent_tokenize(clean) if s.strip()]
        if sents:
            return sents
    except Exception:
        pass
    parts = [p.strip() for p in _SENT_SPLIT_FALLBACK_RE.split(clean) if p.strip()]
    return parts or [clean]


def chunk_context_alignscore(
    context: str,
    max_chunk_words: int = ALIGNSCORE_MAX_CHUNK_WORDS,
) -> list[str]:
    """Split context into sentences and greedily pack contiguous chunks of <= `max_chunk_words`."""
    sents = _sent_tokenize(context)
    if not sents:
        return []
    chunks: list[str] = []
    buf: list[str] = []
    n_words = 0
    for sent in sents:
        w = len(sent.split())
        if buf and n_words + w > max_chunk_words:
            chunks.append(" ".join(buf))
            buf = [sent]
            n_words = w
        else:
            buf.append(sent)
            n_words += w
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def split_claim_sentences_alignscore(claim: str) -> list[str]:
    """Split an atomic claim into sentences (typically 1 sentence)."""
    return _sent_tokenize(claim)


def aggregate_alignscore_nli_sp(
    pair_probs: Sequence[tuple[int, int, float, float]],
    n_claim_sents: int,
) -> tuple[float, float]:
    """Aggregate `(chunk_idx, claim_sent_idx, p_entail, p_contra)` via official `nli_sp` rule.

    Returns `(align_score, max_p_contra)` where:
      - `align_score = mean_{j} max_{i} p_entail(i, j)`
      - `max_p_contra = max_{(i, j)} p_contra(i, j)`
    """
    if n_claim_sents <= 0 or not pair_probs:
        return (0.0, 0.0)
    max_entail_by_sent: dict[int, float] = {j: 0.0 for j in range(n_claim_sents)}
    max_contra = 0.0
    for _, sent_idx, p_entail, p_contra in pair_probs:
        if 0 <= sent_idx < n_claim_sents:
            if p_entail > max_entail_by_sent[sent_idx]:
                max_entail_by_sent[sent_idx] = float(p_entail)
        if p_contra > max_contra:
            max_contra = float(p_contra)
    align_score = sum(max_entail_by_sent.values()) / float(n_claim_sents)
    return (float(align_score), float(max_contra))


def strip_alignscore_state_dict(raw_ckpt: Mapping[str, Any]) -> dict[str, Any]:
    """Unwrap Lightning `state_dict` and strip leading `model.` prefix cleanly."""
    sd = raw_ckpt["state_dict"] if "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], Mapping) else raw_ckpt
    cleaned: dict[str, Any] = {}
    for k, v in sd.items():
        key = str(k)
        if key.startswith("model."):
            key = key[len("model.") :]
        cleaned[key] = v
    return cleaned


def load_alignscore_state_dict(module: Any, raw_ckpt: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Load AlignScore state_dict with strict assertion on all `base_model` and `tri_layer` params.

    Allows ONLY non-parameter buffer discrepancies (e.g. `base_model.embeddings.position_ids`).
    Raises `RuntimeError` if any parameter key is missing or unexpected.
    """
    cleaned = strip_alignscore_state_dict(raw_ckpt)
    incompatible = module.load_state_dict(cleaned, strict=False)
    missing = [k for k in incompatible.missing_keys if k not in _ALLOWED_ALIGNSCORE_BUFFER_KEYS]
    allowed_unexpected = _ALLOWED_ALIGNSCORE_BUFFER_KEYS | _ALLOWED_ALIGNSCORE_MLM_KEYS
    unexpected = [k for k in incompatible.unexpected_keys if k not in allowed_unexpected]
    if missing or unexpected:
        raise RuntimeError(
            f"AlignScore checkpoint state_dict mismatch: missing={missing[:8]} "
            f"(total {len(missing)}), unexpected={unexpected[:8]} (total {len(unexpected)})"
        )
    return missing, unexpected


def _build_alignscore_nn_module(base_model_name: str = ALIGNSCORE_BASE_MODEL) -> Any:
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel

    class _AlignScoreNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = AutoConfig.from_pretrained(base_model_name)
            self.base_model = AutoModel.from_config(cfg)
            hidden = int(cfg.hidden_size)
            self.bin_layer = nn.Linear(hidden, 2)
            self.tri_layer = nn.Linear(hidden, 3)
            self.reg_layer = nn.Linear(hidden, 1)

        def forward_tri_logits(self, **enc: Any) -> Any:
            out = self.base_model(**enc)
            pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0, :]
            return self.tri_layer(pooled)

    return _AlignScoreNet()


class AlignScoreRunner:
    """Context-managed native PyTorch `AlignScore-large` (`355M`, `nli_sp`) runner."""

    def __init__(
        self,
        batch_size: int = 32,
        max_chunk_words: int = ALIGNSCORE_MAX_CHUNK_WORDS,
        max_length: int = ALIGNSCORE_MAX_LENGTH,
        ckpt_path: Path | str | None = None,
        verify_sanity: bool = True,
    ):
        self.batch_size = batch_size
        self.max_chunk_words = max_chunk_words
        self.max_length = max_length
        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else None
        self.verify_sanity = verify_sanity
        self._tok: Any = None
        self._model: Any = None
        self._device: Any = None

    def __enter__(self) -> "AlignScoreRunner":
        import torch
        from dotenv import load_dotenv
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        load_dotenv()
        hf_token = (
            os.environ.get("HF_TOKEN", "").strip()
            or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
            or None
        )
        log_memory_telemetry("alignscore_before_load")
        ckpt = (
            str(self.ckpt_path)
            if self.ckpt_path is not None
            else hf_hub_download(
                repo_id=ALIGNSCORE_HF_REPO,
                filename=ALIGNSCORE_CKPT_FILENAME,
                token=hf_token,
            )
        )
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tok = AutoTokenizer.from_pretrained(ALIGNSCORE_BASE_MODEL, use_fast=True, token=hf_token)
        model = _build_alignscore_nn_module(ALIGNSCORE_BASE_MODEL)
        try:
            raw_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            raw_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
        load_alignscore_state_dict(model, raw_ckpt)
        del raw_ckpt
        self._model = model.to(self._device).eval()
        log_memory_telemetry("alignscore_after_load")
        if self.verify_sanity:
            self._run_sanity_check()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del self._model, self._tok
        self._model = self._tok = None
        cleanup_cuda()
        log_memory_telemetry("alignscore_after_unload")

    def _predict_tri_probs(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[float, float, float]]:
        import torch

        if not pairs:
            return []
        probs_out: list[tuple[float, float, float]] = []
        use_amp = self._device is not None and self._device.type == "cuda"
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            contexts = [c for c, _ in batch]
            claims = [h for _, h in batch]
            enc = self._tok(
                contexts,
                claims,
                max_length=self.max_length,
                truncation="only_first",
                padding="longest",
                return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = self._model.forward_tri_logits(**enc).float()
                else:
                    logits = self._model.forward_tri_logits(**enc).float()
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for p in probs:
                probs_out.append((float(p[0]), float(p[1]), float(p[2])))
        return probs_out

    def _run_sanity_check(self) -> None:
        sanity_pairs = [
            ("Drug A inhibits CYP3A4.", "Drug A inhibits CYP3A4."),
            ("Drug A inhibits CYP3A4.", "Drug A induces CYP3A4."),
        ]
        preds = self._predict_tri_probs(sanity_pairs)
        p_ent_id, _, p_con_id = preds[0]
        p_ent_opp, _, p_con_opp = preds[1]
        print(
            f"[alignscore] sanity check: identical=(ent={p_ent_id:.3f}, con={p_con_id:.3f}), "
            f"opposite=(ent={p_ent_opp:.3f}, con={p_con_opp:.3f})",
            flush=True,
        )
        if p_ent_id < 0.85 or p_con_opp <= p_ent_opp:
            raise RuntimeError(
                f"AlignScore tri_layer label sanity check failed: identical={preds[0]}, opposite={preds[1]}"
            )

    def score_batch(
        self,
        tasks: Sequence[CheckerTask],
        on_result: Callable[[CheckerResult], None] | None = None,
    ) -> list[CheckerResult]:
        spec = get_checker_spec("alignscore")
        if not tasks:
            return []

        t0 = time.perf_counter()
        all_pairs: list[tuple[str, str]] = []
        pair_meta: list[tuple[int, int, int]] = []  # (task_idx, chunk_idx, claim_sent_idx)
        task_shapes: list[tuple[int, int]] = []  # (n_chunks, n_claim_sents)
        empty_flags: list[bool] = []

        for task_idx, task in enumerate(tasks):
            if not task.sentences:
                empty_flags.append(True)
                task_shapes.append((0, 0))
                continue
            chunks = chunk_context_alignscore("\n".join(task.sentences), self.max_chunk_words)
            claim_sents = split_claim_sentences_alignscore(task.claim_text)
            if not chunks or not claim_sents:
                empty_flags.append(True)
                task_shapes.append((len(chunks), len(claim_sents)))
                continue
            empty_flags.append(False)
            task_shapes.append((len(chunks), len(claim_sents)))
            for ci, ch in enumerate(chunks):
                for sj, cs in enumerate(claim_sents):
                    all_pairs.append((ch, cs))
                    pair_meta.append((task_idx, ci, sj))

        tri_probs = self._predict_tri_probs(all_pairs) if all_pairs else []
        grouped: dict[int, list[tuple[int, int, float, float]]] = {i: [] for i in range(len(tasks))}
        for (task_idx, ci, sj), (p_ent, _, p_con) in zip(pair_meta, tri_probs):
            grouped[task_idx].append((ci, sj, p_ent, p_con))

        non_empty_count = max(sum(1 for e in empty_flags if not e), 1)
        per_lat = (time.perf_counter() - t0) / float(non_empty_count)
        now = dt.datetime.now(dt.timezone.utc).isoformat()

        out: list[CheckerResult] = []
        for task_idx, task in enumerate(tasks):
            if empty_flags[task_idx]:
                res = empty_pack_result(spec, task)
            else:
                n_chunks, n_claim_sents = task_shapes[task_idx]
                align_score, p_contra = aggregate_alignscore_nli_sp(grouped[task_idx], n_claim_sents)
                sha = task.resolved_sha256()
                res = CheckerResult(
                    cache_key=make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha),
                    checker_id=spec.checker_id,
                    prompt_version=spec.prompt_version,
                    claim_id=task.claim_id,
                    evidence_sha256=sha,
                    raw_prob=align_score,
                    verdict="SUPPORTED" if align_score >= 0.5 else "INSUFFICIENT",
                    quote="",
                    reasoning=json.dumps(
                        {
                            "p_contra": round(p_contra, 6),
                            "n_chunks": n_chunks,
                            "n_claim_sents": n_claim_sents,
                        }
                    ),
                    latency_sec=per_lat,
                    timestamp=now,
                    failed=False,
                )
            out.append(res)
            if on_result is not None:
                on_result(res)
        return out


# ---------------------------------------------------------------------------
# 2. MedGemma-4B Judge (Evidence-Grounded & Closed-Book, HF + Ollama) (§5)
# ---------------------------------------------------------------------------


def build_closed_book_messages(claim_text: str) -> list[dict[str, str]]:
    """Build B2 closed-book medical judge messages (zero retrieved evidence)."""
    return [
        {"role": "system", "content": B2_CLOSED_BOOK_PROMPT},
        {"role": "user", "content": json.dumps({"claim": str(claim_text)}, ensure_ascii=False)},
    ]


def parse_closed_book_response(raw_text: str) -> tuple[str, str] | None:
    """Parse B2 closed-book JSON response into `(VERDICT_UPPER, reasoning)` or None."""
    parsed = parse_json_object(raw_text)
    if not parsed:
        return None
    verdict = str(parsed.get("verdict", "")).strip().lower()
    if verdict not in VALID_HOLISTIC_VERDICTS:
        return None
    return (verdict.upper(), str(parsed.get("reasoning", "") or ""))


def resolve_medgemma_backend(
    requested: str = "auto",
    hf_token: str | None = None,
    hf_token_path: Path | str | None = None,
) -> str:
    """Resolve `auto|transformers|ollama` backend cleanly without making network calls."""
    mode = str(requested or "auto").strip().lower()
    if mode in ("transformers", "ollama"):
        return mode
    if mode != "auto":
        raise ValueError(f"Unsupported MedGemma backend: {requested!r} (expected auto|transformers|ollama)")

    tok = (
        (hf_token or "").strip()
        or os.environ.get("HF_TOKEN", "").strip()
        or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
    )
    if tok:
        return "transformers"
    token_file = (
        Path(hf_token_path)
        if hf_token_path is not None
        else Path.home() / ".cache" / "huggingface" / "token"
    )
    if token_file.exists():
        try:
            if token_file.read_text(encoding="utf-8").strip():
                return "transformers"
        except OSError:
            pass
    return "ollama"


def _resolve_ollama_medgemma_tag(
    ollama_url: str,
    requested_model: str,
    session: requests.Session,
    timeout_sec: float = 15.0,
) -> str:
    resp = session.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=timeout_sec)
    resp.raise_for_status()
    models = [str(m.get("name", "")) for m in resp.json().get("models", []) if m.get("name")]
    if requested_model in models:
        return requested_model
    for name in models:
        low = name.lower()
        if "medgemma" in low and "4b" in low:
            return name
    raise RuntimeError(
        f"MedGemma-4B model {requested_model!r} is not pulled in Ollama ({ollama_url}). "
        f"Available models: {models}. Pull it once with:\n"
        f"  ollama pull {requested_model}"
    )


class MedGemmaRunner:
    """Context-managed MedGemma-4B 3-class judge (`grounded` or `closed_book`, HF or Ollama)."""

    def __init__(
        self,
        mode: str = "grounded",
        backend: str = "auto",
        hf_model_name: str = DEFAULT_MEDGEMMA_HF_MODEL,
        ollama_model: str = DEFAULT_MEDGEMMA_OLLAMA_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        max_new_tokens: int = 300,
        max_retries: int = 2,
        batch_size: int = 8,
        session: requests.Session | None = None,
        timeout_sec: float = 120.0,
    ):
        if mode not in ("grounded", "closed_book"):
            raise ValueError(f"Unsupported MedGemma mode: {mode!r} (expected grounded|closed_book)")
        self.mode = mode
        self.checker_id = "medgemma_4b_holistic" if mode == "grounded" else "medgemma_4b_closed_book"
        self.requested_backend = backend
        self.resolved_backend = resolve_medgemma_backend(backend)
        self.hf_model_name = hf_model_name
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.max_retries = max_retries
        self.batch_size = max(1, int(batch_size))
        self.timeout_sec = timeout_sec
        self._session = session
        self._owns_session = session is None
        self._resolved_ollama_tag: str = ollama_model
        self._tok: Any = None
        self._model: Any = None

    def __enter__(self) -> "MedGemmaRunner":
        from dotenv import load_dotenv

        load_dotenv()
        self.resolved_backend = resolve_medgemma_backend(self.requested_backend)
        log_memory_telemetry(f"{self.checker_id}_{self.resolved_backend}_before_load")

        if self.resolved_backend == "transformers":
            import torch
            from transformers import AutoTokenizer, BitsAndBytesConfig

            try:
                from transformers import AutoModelForImageTextToText as _AutoModelCls
            except ImportError:
                from transformers import AutoModelForCausalLM as _AutoModelCls

            hf_token = (
                os.environ.get("HF_TOKEN", "").strip()
                or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
                or None
            )
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self._tok = AutoTokenizer.from_pretrained(self.hf_model_name, token=hf_token)
            self._tok.padding_side = "left"
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self._model = _AutoModelCls.from_pretrained(
                self.hf_model_name,
                token=hf_token,
                dtype=torch.bfloat16,
                quantization_config=bnb_cfg,
                low_cpu_mem_usage=True,
                device_map={"": 0} if torch.cuda.is_available() else "auto",
            ).eval()
        else:
            if self._session is None:
                self._session = requests.Session()
                self._owns_session = True
            self._resolved_ollama_tag = _resolve_ollama_medgemma_tag(
                self.ollama_url, self.ollama_model, self._session
            )

        log_memory_telemetry(f"{self.checker_id}_{self.resolved_backend}_after_load")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.resolved_backend == "transformers":
            del self._model, self._tok
            self._model = self._tok = None
            cleanup_cuda()
        else:
            # Release Ollama VRAM/RAM cleanly before any downstream GPU model loads (§11.2).
            if self._session is not None:
                try:
                    self._session.post(
                        f"{self.ollama_url}/api/chat",
                        json={"model": self._resolved_ollama_tag, "messages": [], "keep_alive": 0},
                        timeout=10.0,
                    )
                except Exception:
                    pass
                if self._owns_session:
                    self._session.close()
                    self._session = None
        log_memory_telemetry(f"{self.checker_id}_{self.resolved_backend}_after_unload")

    def _build_messages(self, task: CheckerTask) -> list[dict[str, str]]:
        if self.mode == "grounded":
            return build_holistic_messages(task.claim_text, task.sentences)
        return build_closed_book_messages(task.claim_text)

    def _parse_output(self, raw_text: str) -> tuple[str, str, str] | None:
        if self.mode == "grounded":
            return parse_holistic_response(raw_text)
        parsed = parse_closed_book_response(raw_text)
        if parsed is None:
            return None
        verdict, reasoning = parsed
        return (verdict, "", reasoning)

    def _generate_transformers(
        self, msgs: list[dict[str, str]], max_new_tokens: int | None = None
    ) -> tuple[str, int, int]:
        import torch

        prompt = self._tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = self._tok(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=3584,
            add_special_tokens=False,
        )
        device = next(self._model.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = self._model.generate(
                **enc,
                max_new_tokens=int(max_new_tokens or self.max_new_tokens),
                do_sample=False,
                pad_token_id=self._tok.pad_token_id,
            )
        in_len = int(enc["input_ids"].shape[1])
        gen_ids = out[0, in_len:]
        raw_text = self._tok.decode(gen_ids, skip_special_tokens=True).strip()
        return raw_text, in_len, int(gen_ids.shape[0])

    def _generate_ollama(self, msgs: list[dict[str, str]]) -> tuple[str, int, int]:
        assert self._session is not None
        payload = {
            "model": self._resolved_ollama_tag,
            "messages": msgs,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "num_ctx": 4096,
                "num_predict": int(self.max_new_tokens),
            },
        }
        resp = self._session.post(
            f"{self.ollama_url}/api/chat",
            json=payload,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message") or {}
        raw_text = str(msg.get("content", "") or "").strip()
        in_tok = int(data.get("prompt_eval_count", 0) or 0)
        out_tok = int(data.get("eval_count", 0) or 0)
        return raw_text, in_tok, out_tok

    def score_one(self, task: CheckerTask) -> CheckerResult:
        spec = get_checker_spec(self.checker_id)
        if self.mode == "grounded" and not task.sentences:
            return empty_pack_result(spec, task)

        sha = CLOSED_BOOK_EVIDENCE_SHA256 if self.mode == "closed_book" else task.resolved_sha256()
        ck = make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha)
        base_msgs = self._build_messages(task)

        last_err = ""
        t_start = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            msgs = list(base_msgs)
            if attempt > 0:
                msgs = list(base_msgs)
                # Keep strict system -> user alternation (Gemma-3 rejects consecutive user turns).
                msgs[-1] = {
                    "role": "user",
                    "content": (
                        f"{msgs[-1]['content']}\n\n"
                        "IMPORTANT: Your previous reply was truncated or not valid JSON. Respond ONLY with a compact "
                        'single JSON object containing "verdict" ("supported", "contradicted", or "insufficient"), '
                        'a short "quote" (at most 20 words; do not copy long lists), and a concise one-sentence "reasoning".'
                    ),
                }
            try:
                if self.resolved_backend == "transformers":
                    tok_budget = max(self.max_new_tokens, 512) if attempt > 0 else self.max_new_tokens
                    raw_text, in_tok, out_tok = self._generate_transformers(msgs, max_new_tokens=tok_budget)
                else:
                    raw_text, in_tok, out_tok = self._generate_ollama(msgs)
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
                continue

            parsed = self._parse_output(raw_text)
            if parsed is not None:
                verdict, quote, reasoning = parsed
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
                    latency_sec=time.perf_counter() - t_start,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=0.0,
                    timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
                    failed=False,
                )
            last_err = f"malformed_json: {raw_text[:120]}"

        return CheckerResult(
            cache_key=ck,
            checker_id=spec.checker_id,
            prompt_version=spec.prompt_version,
            claim_id=task.claim_id,
            evidence_sha256=sha,
            raw_prob=None,
            verdict="",
            quote="",
            reasoning=f"medgemma_error: {last_err}",
            latency_sec=time.perf_counter() - t_start,
            cost_usd=0.0,
            timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
            failed=True,
        )

    def _generate_transformers_batch(
        self, msgs_list: Sequence[list[dict[str, str]]]
    ) -> list[tuple[str, int, int]]:
        import torch

        prompts = [
            self._tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
            for m in msgs_list
        ]
        enc = self._tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3584,
            add_special_tokens=False,
        )
        device = next(self._model.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}
        in_len = int(enc["input_ids"].shape[1])
        attn_lens = enc["attention_mask"].sum(dim=1).tolist()
        with torch.no_grad():
            out = self._model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tok.pad_token_id,
            )
        results: list[tuple[str, int, int]] = []
        for i in range(len(msgs_list)):
            gen_ids = out[i, in_len:]
            raw_text = self._tok.decode(gen_ids, skip_special_tokens=True).strip()
            pad_id = self._tok.pad_token_id
            eos_id = self._tok.eos_token_id
            n_out = int(
                sum(1 for t in gen_ids.tolist() if t != pad_id and t != eos_id)
            )
            results.append((raw_text, int(attn_lens[i]), n_out))
        return results

    def score_batch(
        self,
        tasks: Sequence[CheckerTask],
        on_result: Callable[[CheckerResult], None] | None = None,
    ) -> list[CheckerResult]:
        if (
            self.resolved_backend == "transformers"
            and self.batch_size > 1
            and self._model is not None
            and len(tasks) > 1
        ):
            spec = get_checker_spec(self.checker_id)
            out: list[CheckerResult | None] = [None] * len(tasks)
            pending_indices: list[int] = []
            for i, task in enumerate(tasks):
                if self.mode == "grounded" and not task.sentences:
                    res = empty_pack_result(spec, task)
                    out[i] = res
                    if on_result is not None:
                        on_result(res)
                else:
                    pending_indices.append(i)

            done = len(tasks) - len(pending_indices)
            for start in range(0, len(pending_indices), self.batch_size):
                chunk_idx = pending_indices[start : start + self.batch_size]
                chunk_tasks = [tasks[i] for i in chunk_idx]
                msgs_list = [self._build_messages(t) for t in chunk_tasks]
                t0 = time.perf_counter()
                try:
                    batch_gens = self._generate_transformers_batch(msgs_list)
                    per_lat = (time.perf_counter() - t0) / float(len(chunk_tasks))
                    now = dt.datetime.now(dt.timezone.utc).isoformat()
                except Exception:
                    batch_gens = None
                    per_lat = 0.0
                    now = ""

                for local_i, global_i in enumerate(chunk_idx):
                    task = chunk_tasks[local_i]
                    res_item: CheckerResult | None = None
                    if batch_gens is not None:
                        raw_text, in_tok, out_tok = batch_gens[local_i]
                        parsed = self._parse_output(raw_text)
                        if parsed is not None:
                            verdict, quote, reasoning = parsed
                            sha = (
                                CLOSED_BOOK_EVIDENCE_SHA256
                                if self.mode == "closed_book"
                                else task.resolved_sha256()
                            )
                            res_item = CheckerResult(
                                cache_key=make_checker_cache_key(
                                    spec.checker_id, spec.prompt_version, task.claim_id, sha
                                ),
                                checker_id=spec.checker_id,
                                prompt_version=spec.prompt_version,
                                claim_id=task.claim_id,
                                evidence_sha256=sha,
                                raw_prob=None,
                                verdict=verdict,
                                quote=quote,
                                reasoning=reasoning,
                                latency_sec=per_lat,
                                input_tokens=in_tok,
                                output_tokens=out_tok,
                                cost_usd=0.0,
                                timestamp=now,
                                failed=False,
                            )
                    if res_item is None:
                        # Single-item retry fallback for any malformed JSON or batch OOM.
                        res_item = self.score_one(task)
                    out[global_i] = res_item
                    if on_result is not None:
                        on_result(res_item)
                    done += 1
                if done % 24 < self.batch_size or done == len(tasks):
                    print(
                        f"  [{self.checker_id}:{self.resolved_backend}] {done}/{len(tasks)} "
                        f"({per_lat:.2f}s/claim)",
                        flush=True,
                    )
            return [r for r in out if r is not None]

        out_seq: list[CheckerResult] = []
        for idx, task in enumerate(tasks, start=1):
            res = self.score_one(task)
            out_seq.append(res)
            if on_result is not None:
                on_result(res)
            if idx % 25 == 0 or idx == len(tasks):
                print(f"  [{self.checker_id}:{self.resolved_backend}] {idx}/{len(tasks)}", flush=True)
        return out_seq
