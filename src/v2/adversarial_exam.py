"""Adversarial exam (126 falsified perturbed claims) pack loader, frozen cache, and evaluator (v2).

Deterministically reconstructs the exact 126 falsified perturbed items (`section == "perturbed"` and
`label == "unsupported"` in `data/gold/judge_exam_labels_v1.csv`) and their frozen curated
evidence sentences matching `scripts/diagnostics/judge_exam.py::build_items`, with zero legacy
global side effects and zero LLM calls.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.adjudication.claim_frame import (
    ACTION_ACTIVATES,
    ACTION_BLOCKS,
    ACTION_INDUCES,
    ACTION_INHIBITS,
    ACTION_METABOLISED_BY,
    ACTION_SUBSTRATE_OF,
    DIR_DECREASES,
    DIR_INCREASES,
    KIND_CLASS_MEMBERSHIP,
    KIND_DRUG_TARGET,
    KIND_PD_EFFECT,
    ClaimFrame,
)
from src.adjudication.drug_property_store import DrugPropertyStore
from src.adjudication.evidence_store import EvidenceStore
from src.adjudication.gate import assess
from src.adjudication.normalisation import resolve as resolve_target
from src.adjudication.pipeline import frames_from_linked_triples
from src.adjudication.retrieval import retrieve
from src.v2.benchmark import load_adversarial_exam, wilson_ci
from src.v2.checkers import CheckerTask
from src.v2.paths import resolve_path
from src.v2.retrieval import compute_evidence_sha256

PERTURBATION_KINDS: tuple[str, ...] = (
    "action_flip",
    "direction_flip",
    "paralog_swap",
    "partner_swap",
    "object_swap",
)

ADVERSARIAL_EXAM_COLUMNS: tuple[str, ...] = (
    "comparator_id",
    "model_name",
    "threshold_or_rule",
    "n_items",
    "n_false_accepted",
    "false_accept_rate",
    "false_accept_ci_low",
    "false_accept_ci_high",
    "rejection_rate",
    "n_contradicted",
    "contradiction_catch_rate",
    "catch_ci_low",
    "catch_ci_high",
    "far_action_flip",
    "far_direction_flip",
    "far_paralog_swap",
    "far_partner_swap",
    "far_object_swap",
    "sec_per_claim",
    "cost_usd_per_1k",
)

_ACTION_FLIP: tuple[tuple[str, tuple[str, str]], ...] = (
    (ACTION_INHIBITS, (ACTION_INDUCES, "induces")),
    (ACTION_INDUCES, (ACTION_INHIBITS, "inhibits")),
    (ACTION_BLOCKS, (ACTION_ACTIVATES, "activates")),
    (ACTION_ACTIVATES, (ACTION_BLOCKS, "blocks")),
    (ACTION_METABOLISED_BY, (ACTION_INHIBITS, "inhibits")),
    (ACTION_SUBSTRATE_OF, (ACTION_INHIBITS, "inhibits")),
)
_PARALOG_PAIRS: tuple[tuple[str, str], ...] = (
    ("CYP2C9", "CYP2C19"),
    ("CYP2C19", "CYP2C9"),
    ("CYP3A4", "CYP3A5"),
    ("CYP2D6", "CYP2D7"),
    ("CYP1A2", "CYP1A1"),
    ("CYP2B6", "CYP2C8"),
    ("CYP3A", "CYP2C9"),
)
_SWAP_KINDS: frozenset[str] = frozenset({KIND_CLASS_MEMBERSHIP, KIND_DRUG_TARGET, KIND_PD_EFFECT})
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class AdversarialExamPack:
    """One frozen falsified adversarial exam item and its curated evidence sentences."""

    item_id: str
    base_claim_id: str
    perturbation_kind: str
    claim_text: str
    sentences: tuple[str, ...]
    evidence_sha256: str
    tier: str
    drug_a: str = ""
    drug_b: str = ""

    def to_record(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "base_claim_id": self.base_claim_id,
            "perturbation_kind": self.perturbation_kind,
            "claim_text": self.claim_text,
            "sentences": list(self.sentences),
            "evidence_sha256": self.evidence_sha256,
            "tier": self.tier,
            "drug_a": self.drug_a,
            "drug_b": self.drug_b,
        }

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "AdversarialExamPack":
        sents = tuple(str(s) for s in rec.get("sentences", ()))
        sha = str(rec.get("evidence_sha256", "") or compute_evidence_sha256(sents))
        return cls(
            item_id=str(rec["item_id"]),
            base_claim_id=str(rec["base_claim_id"]),
            perturbation_kind=str(rec["perturbation_kind"]),
            claim_text=str(rec["claim_text"]),
            sentences=sents,
            evidence_sha256=sha,
            tier=str(rec.get("tier", "")),
            drug_a=str(rec.get("drug_a", "")),
            drug_b=str(rec.get("drug_b", "")),
        )

    def to_checker_task(self) -> CheckerTask:
        return CheckerTask(
            claim_id=self.item_id,
            claim_text=self.claim_text,
            sentences=self.sentences,
            evidence_sha256=self.evidence_sha256,
        )


def _format_claim_text(frame: ClaimFrame) -> str:
    parts = [
        str(frame.subject_mention or "").strip(),
        str(frame.relation_text or "").strip(),
        str(frame.object_text or "").strip(),
    ]
    return _WS_RE.sub(" ", " ".join(p for p in parts if p)).strip()


def _perturb_frame(frame: ClaimFrame, donors_fn: Any) -> list[tuple[str, ClaimFrame]]:
    """Deterministic mechanical corruptions matching `scripts/diagnostics/judge_exam.py::perturb`."""
    action_flip = dict(_ACTION_FLIP)
    paralog_map = dict(_PARALOG_PAIRS)
    out: list[tuple[str, ClaimFrame]] = []
    if frame.action in action_flip:
        act, verb = action_flip[frame.action]
        out.append(("action_flip", replace(frame, action=act, relation_text=verb)))
    if frame.effect_direction in (DIR_INCREASES, DIR_DECREASES):
        d = DIR_DECREASES if frame.effect_direction == DIR_INCREASES else DIR_INCREASES
        out.append(("direction_flip", replace(frame, effect_direction=d, relation_text=d)))
    tgt = frame.object_target
    if tgt is not None and tgt.canonical in paralog_map:
        new_t = paralog_map[tgt.canonical]
        out.append(
            (
                "paralog_swap",
                replace(
                    frame,
                    object_mention=new_t,
                    object_phrase=None,
                    object_target=resolve_target(new_t),
                ),
            )
        )
    if (
        frame.object_type == "drug"
        and frame.object_target is None
        and frame.subject_type == "drug"
        and "zolpidem" not in frame.object_mention.lower()
    ):
        out.append(
            (
                "partner_swap",
                replace(
                    frame,
                    object_mention="Zolpidem",
                    object_id="DB00425",
                    object_phrase=None,
                ),
            )
        )
    if frame.assertion_kind in _SWAP_KINDS:
        donor_obj = donors_fn(frame)
        if donor_obj is not None:
            out.append(
                (
                    "object_swap",
                    replace(
                        frame,
                        object_mention=donor_obj,
                        object_phrase=None,
                        object_id=None,
                        object_type=None,
                        object_target=None,
                    ),
                )
            )
    return out


def build_adversarial_exam_packs(config_path: Path | str | None = None) -> list[AdversarialExamPack]:
    """Deterministically reconstruct the 126 falsified perturbed adversarial exam packs."""
    labels_df = load_adversarial_exam(perturbed_only=True, config_path=config_path)
    target_order = [str(x) for x in labels_df["item_id"].tolist()]
    target_set = set(target_order)

    ddinter_path = resolve_path("processed", "ddinter_evidence_store", config_path)
    profiles_path = resolve_path("processed", "drug_property_store", config_path)
    tables_dir = resolve_path("results", "tables_dir", config_path)

    store = EvidenceStore.load(ddinter_path)
    profiles = DrugPropertyStore.load(profiles_path)

    triples = pd.read_csv(tables_dir / "c3_c2_vertical_slice_triples.csv")
    if "arm" in triples.columns:
        triples = triples[triples["arm"] == "B"].copy()
    frames = frames_from_linked_triples(triples)
    v3c = pd.read_csv(tables_dir / "c2_v3c_claims.csv").set_index("claim_id")

    base_items: list[dict[str, Any]] = []
    for frame in frames:
        has_pair = not store.records_for_pair(frame.drug_a, frame.drug_b).empty
        if not assess(frame, has_pair_record=has_pair).adjudicable:
            continue
        retrieval = retrieve(frame, store, profile_store=profiles)
        if retrieval.sentences:
            if frame.claim_id in v3c.index and v3c.at[frame.claim_id, "verdict"] in (
                "SUPPORTED",
                "PARTIALLY_SUPPORTED",
            ):
                base_items.append({"item_id": frame.claim_id, "frame": frame, "retrieval": retrieval})

    by_kind: dict[str, list[ClaimFrame]] = {}
    for item in sorted(base_items, key=lambda x: str(x["item_id"])):
        by_kind.setdefault(item["frame"].assertion_kind, []).append(item["frame"])

    def _donors(frame: ClaimFrame) -> str | None:
        pool = by_kind.get(frame.assertion_kind, [])
        pool_ids = [p.claim_id for p in pool]
        idx = pool_ids.index(frame.claim_id) if frame.claim_id in pool_ids else -1
        for cand in pool[idx + 1 :] + pool[: max(idx, 0)]:
            if (
                cand.subject_id != frame.subject_id
                and cand.object_text.strip().lower() != frame.object_text.strip().lower()
            ):
                return cand.object_text
        return None

    packs_by_id: dict[str, AdversarialExamPack] = {}
    for item in base_items:
        base_id = str(item["item_id"])
        retrieval = item["retrieval"]
        sents = tuple(str(s.sentence) for s in retrieval.sentences)
        sha = compute_evidence_sha256(sents)
        tier = str(retrieval.tier)
        for kind, pf in _perturb_frame(item["frame"], _donors):
            pid = f"{base_id}~{kind}"
            if pid not in target_set:
                continue
            packs_by_id[pid] = AdversarialExamPack(
                item_id=pid,
                base_claim_id=base_id,
                perturbation_kind=kind,
                claim_text=_format_claim_text(pf),
                sentences=sents,
                evidence_sha256=sha,
                tier=tier,
                drug_a=str(pf.drug_a or ""),
                drug_b=str(pf.drug_b or ""),
            )

    missing = [iid for iid in target_order if iid not in packs_by_id]
    if missing:
        raise AssertionError(
            f"Failed to reconstruct {len(missing)} adversarial exam packs (sample: {missing[:5]})"
        )
    ordered = [packs_by_id[iid] for iid in target_order]
    if len(ordered) != 126:
        raise AssertionError(f"Expected exactly 126 adversarial exam packs, got {len(ordered)}")
    return ordered


def save_adversarial_exam_packs(packs: Sequence[AdversarialExamPack], path: Path | str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for pack in packs:
            fh.write(json.dumps(pack.to_record(), ensure_ascii=False) + "\n")
    return out_path


def load_adversarial_exam_packs(path: Path | str) -> list[AdversarialExamPack]:
    in_path = Path(path)
    packs: list[AdversarialExamPack] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                packs.append(AdversarialExamPack.from_record(json.loads(line)))
    return packs


def load_or_build_adversarial_exam_packs(
    cache_path: Path | str | None = None,
    config_path: Path | str | None = None,
    force_rebuild: bool = False,
) -> list[AdversarialExamPack]:
    """Load frozen 126-item adversarial exam packs from JSONL cache, or build & save once."""
    resolved = (
        Path(cache_path)
        if cache_path is not None
        else resolve_path("v2_caches", "adversarial_exam_packs_jsonl", config_path)
    )
    if resolved.exists() and not force_rebuild:
        packs = load_adversarial_exam_packs(resolved)
        if len(packs) == 126:
            return packs
    packs = build_adversarial_exam_packs(config_path=config_path)
    save_adversarial_exam_packs(packs, resolved)
    return packs


def packs_to_dataframe(packs: Sequence[AdversarialExamPack]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "item_id": p.item_id,
                "base_claim_id": p.base_claim_id,
                "perturbation_kind": p.perturbation_kind,
                "claim_text": p.claim_text,
                "n_sentences": len(p.sentences),
                "evidence_sha256": p.evidence_sha256,
                "tier": p.tier,
                "drug_a": p.drug_a,
                "drug_b": p.drug_b,
            }
            for p in packs
        ]
    )


def evaluate_adversarial_exam(
    exam_df: pd.DataFrame | Sequence[AdversarialExamPack],
    accepted_mask: Sequence[bool] | np.ndarray,
    flagged_mask: Sequence[bool] | np.ndarray | None = None,
    *,
    comparator_id: str = "",
    model_name: str = "",
    threshold_or_rule: str = "",
    latencies: Sequence[float] | None = None,
    costs: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Evaluate predictions on the falsified adversarial exam (all items are false by construction).

    Returns `false_accept_rate` (lower is better), `rejection_rate = 1 - false_accept_rate`,
    `contradiction_catch_rate` (higher is better), 95% Wilson CIs, and per-perturbation FARs.
    """
    df = exam_df if isinstance(exam_df, pd.DataFrame) else packs_to_dataframe(exam_df)
    n = len(df)
    acc = np.asarray(accepted_mask, dtype=bool)
    flg = np.zeros(n, dtype=bool) if flagged_mask is None else np.asarray(flagged_mask, dtype=bool)
    if len(acc) != n or len(flg) != n:
        raise ValueError("Adversarial exam masks must match exam length")

    n_fa = int(acc.sum())
    n_con = int(flg.sum())
    far, far_lo, far_hi = wilson_ci(n_fa, n)
    catch, catch_lo, catch_hi = wilson_ci(n_con, n)

    kinds = df["perturbation_kind"].astype(str).to_numpy()
    far_by_kind: dict[str, float | None] = {}
    for kind in PERTURBATION_KINDS:
        k_mask = kinds == kind
        k_n = int(k_mask.sum())
        far_by_kind[f"far_{kind}"] = (float(acc[k_mask].sum() / k_n) if k_n > 0 else None)

    sec_per_claim = float(np.mean(latencies)) if latencies is not None and len(latencies) > 0 else 0.0
    cost_per_1k = (
        float(1000.0 * np.sum(costs) / max(n, 1)) if costs is not None and len(costs) > 0 else 0.0
    )

    return {
        "comparator_id": comparator_id,
        "model_name": model_name,
        "threshold_or_rule": threshold_or_rule,
        "n_items": n,
        "n_false_accepted": n_fa,
        "false_accept_rate": far,
        "false_accept_ci_low": far_lo,
        "false_accept_ci_high": far_hi,
        "rejection_rate": (None if far is None else 1.0 - far),
        "n_contradicted": n_con,
        "contradiction_catch_rate": catch,
        "catch_ci_low": catch_lo,
        "catch_ci_high": catch_hi,
        **far_by_kind,
        "sec_per_claim": sec_per_claim,
        "cost_usd_per_1k": cost_per_1k,
    }
