"""Zero-Benchmark-Drug Epistemic Cross-Modal Training Corpus Builder (Phase 5A, Novelties 2 & 3).

Constructs a strictly non-benchmark (`0/342` Dev∪Test drugs, `0/459` benchmark claims),
100% deterministic, 3-class (`SUPPORTED` / `CONTRADICTED` / `INSUFFICIENT`) pharmacology
training corpus across five provenance-tagged buckets:
  1. `fda_ddinter_neg_refutation` (Novelty 3): Real non-benchmark FDA DailyMed & DDInter
     negative clinical-study sentences paired with hedged/asserted positive DDI claims
     (`CONTRADICTED`), aligned negative claims (`SUPPORTED`), and unmentioned-endpoint/partner
     controls (`INSUFFICIENT`), plus linearized `kb_text`.
  2. `fda_ddinter_pos_grounded`: Real non-benchmark FDA DailyMed, DDInter, and DrugBank
     profile sentences paired with faithful paraphrases (`SUPPORTED`), minimal-pair direction /
     clearance / action / negation / paralog flips (`CONTRADICTED`), and unmentioned-endpoint /
     wrong-partner controls (`INSUFFICIENT`), plus linearized `kb_text`.
  3. `kb_contrastive_exclusive` (Novelty 2a): Non-benchmark `UnifiedRoleKB` + `ClinicalPDAxisKB`
     facts covering `SUPPORTED` single-drug & two-hop pairs plus all 7 exclusive `CONTRADICTED`
     flips (`pk_polarity_flip`, `pd_polarity_flip`, `paralog_swap`, `potency_flip`,
     `exclusivity_perpetrator_flip`, `two_hop_direction_flip`, `perp_victim_reversal`),
     with realistic non-circular background prose attached on ~60% of examples.
  4. `kb_dual_role_insufficient` (Novelty 2b): Open-world multi-valued hard `INSUFFICIENT`
     negatives (`substrate_vs_inhibitor_same_cyp`, `inhibitor_vs_non_exclusive_substrate`,
     `wrong_cyp_silent_evidence`, `unranked_vs_strong_potency`, `unranked_vs_primary_exclusivity`,
     `in_vitro_only_vs_asserted`, and `silent_empty_evidence`).
  5. `scifact_train`: `SciFact claims_train.jsonl` (strictly excluding `claims_dev.jsonl`,
     dev-exclusive `doc_id`s, and any pair mentioning a benchmark drug name).

Hard anti-leakage invariants:
  - Zero overlap with ALL `342` benchmark DrugBank IDs (`dev_drug_ids | test_drug_ids`).
  - Zero word-boundary matches of any stopword-guarded benchmark drug canonical name or
    synonym (`len >= 4`) in `claim_text`, `evidence_text`, or `kb_text`.
  - Connected-component drug-disjoint `85% / 15%` `train / val` split inside the non-benchmark
    corpus (`0` shared DrugBank IDs between `train` and `val`).
  - Zero module-level mutable global state; zero network or GPU calls.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.adjudication.label_store import DrugBankNames
from src.v2.benchmark import UnifiedBenchmark, load_benchmark
from src.v2.kb_linearizer import (
    linearize_kb_evidence,
    verbalize_pd_axis_pair,
    verbalize_role_fact,
)
from src.v2.paths import resolve_path
from src.v2.pd_axis_kb import (
    AXIS_ANTICHOLINERGIC,
    AXIS_BLEEDING,
    AXIS_CARDIOVASCULAR_BP,
    AXIS_CARDIOVASCULAR_HR,
    AXIS_CNS_DEPRESSION,
    AXIS_HEPATOTOXICITY,
    AXIS_HYPERKALEMIA,
    AXIS_HYPOGLYCEMIA,
    AXIS_MYELOSUPPRESSION,
    AXIS_NEPHROTOXICITY,
    AXIS_QTC_PROLONGATION,
    AXIS_SEIZURE_THRESHOLD,
    AXIS_SEROTONERGIC,
    ClinicalPDAxisKB,
    PDAxisFact,
)
from src.v2.role_kb import (
    STRUCTURED_TIERS,
    TIER1_FDA,
    TIER2_FLOCKHART,
    TIER3_CHEMBL,
    TIER4A_DRUGBANK_CAT,
    RoleFact,
    UnifiedRoleKB,
    load_role_kb,
    same_pk_target,
)

# ---------------------------------------------------------------------------
# Schema Constants & Anti-Leakage Stopwords
# ---------------------------------------------------------------------------

LABEL_SUPPORTED = "SUPPORTED"
LABEL_CONTRADICTED = "CONTRADICTED"
LABEL_INSUFFICIENT = "INSUFFICIENT"
VALID_CORPUS_LABELS: frozenset[str] = frozenset(
    {LABEL_SUPPORTED, LABEL_CONTRADICTED, LABEL_INSUFFICIENT}
)

BUCKET_NEG_REFUTATION = "fda_ddinter_neg_refutation"
BUCKET_POS_GROUNDED = "fda_ddinter_pos_grounded"
BUCKET_KB_CONTRASTIVE = "kb_contrastive_exclusive"
BUCKET_KB_DUAL_ROLE = "kb_dual_role_insufficient"
BUCKET_SCIFACT_TRAIN = "scifact_train"

ALL_BUCKETS: tuple[str, ...] = (
    BUCKET_NEG_REFUTATION,
    BUCKET_POS_GROUNDED,
    BUCKET_KB_CONTRASTIVE,
    BUCKET_KB_DUAL_ROLE,
    BUCKET_SCIFACT_TRAIN,
)

PHARMACOLOGY_BUCKETS: frozenset[str] = frozenset(
    {
        BUCKET_NEG_REFUTATION,
        BUCKET_POS_GROUNDED,
        BUCKET_KB_CONTRASTIVE,
        BUCKET_KB_DUAL_ROLE,
    }
)

EXCLUSIVE_FLIP_KINDS: tuple[str, ...] = (
    "pk_polarity_flip",
    "pd_polarity_flip",
    "paralog_swap",
    "potency_flip",
    "exclusivity_perpetrator_flip",
    "two_hop_direction_flip",
    "perp_victim_reversal",
)

CORPUS_COLUMNS: tuple[str, ...] = (
    "example_id",
    "source_bucket",
    "claim_text",
    "evidence_text",
    "kb_text",
    "label",
    "drug_a_id",
    "drug_b_id",
    "drug_a",
    "drug_b",
    "corruption_kind",
    "val_split",
)

CORPUS_SUMMARY_COLUMNS: tuple[str, ...] = (
    "source_bucket",
    "n_examples",
    "n_train",
    "n_val",
    "n_supported",
    "n_contradicted",
    "n_insufficient",
    "n_unique_drugs",
    "n_bench_drug_id_overlaps",
    "n_bench_drug_name_overlaps",
    "pct_with_prose",
    "pct_with_kb",
    "mean_claim_chars",
    "mean_evidence_chars",
    "mean_kb_chars",
)

GENERIC_DRUG_SYNONYM_STOPWORDS: frozenset[str] = frozenset(
    {
        "acid",
        "salt",
        "water",
        "iron",
        "base",
        "urea",
        "zinc",
        "gold",
        "lead",
        "lime",
        "soda",
        "oil",
        "gas",
        "air",
        "ash",
        "gum",
        "wax",
        "tar",
        "ice",
        "milk",
        "beer",
        "wine",
    }
)

# Common CYP isoforms & paralog swap pairs for controlled pharmacological corruptions
COMMON_CYP_ISOFORMS: tuple[str, ...] = (
    "CYP3A4",
    "CYP2D6",
    "CYP2C9",
    "CYP2C19",
    "CYP1A2",
    "CYP2B6",
    "CYP2C8",
    "CYP2E1",
)

CYP_PARALOG_SWAPS: dict[str, tuple[str, ...]] = {
    "CYP3A4": ("CYP3A5", "CYP2C9", "CYP2D6"),
    "CYP3A5": ("CYP3A4", "CYP2C9"),
    "CYP2C9": ("CYP2C19", "CYP2C8", "CYP2D6"),
    "CYP2C19": ("CYP2C9", "CYP2C8", "CYP3A4"),
    "CYP2C8": ("CYP2C9", "CYP2C19"),
    "CYP2D6": ("CYP2C9", "CYP3A4", "CYP1A2"),
    "CYP1A2": ("CYP2D6", "CYP2C19", "CYP3A4"),
    "CYP2B6": ("CYP2C9", "CYP3A4", "CYP1A2"),
    "CYP2E1": ("CYP1A2", "CYP2C9"),
    "ABCB1": ("ABCG2", "SLCO1B1"),
    "ABCG2": ("ABCB1", "SLCO1B1"),
    "SLCO1B1": ("SLCO1B3", "ABCB1"),
    "SLCO1B3": ("SLCO1B1", "ABCB1"),
}

_AXIS_ENDPOINT_PHRASE: dict[str, str] = {
    AXIS_HYPOGLYCEMIA: "hypoglycemia and blood glucose lowering",
    AXIS_BLEEDING: "bleeding and hemorrhagic events",
    AXIS_QTC_PROLONGATION: "QTc interval prolongation and ventricular arrhythmias",
    AXIS_SEROTONERGIC: "serotonin syndrome",
    AXIS_CNS_DEPRESSION: "central nervous system depression and sedation",
    AXIS_ANTICHOLINERGIC: "anticholinergic adverse effects",
    AXIS_HYPERKALEMIA: "hyperkalemia and elevated serum potassium",
    AXIS_CARDIOVASCULAR_BP: "blood pressure lowering and hypotension",
    AXIS_CARDIOVASCULAR_HR: "heart rate and beta-adrenergic cardiovascular effects",
    AXIS_SEIZURE_THRESHOLD: "seizures due to lowered seizure threshold",
    AXIS_NEPHROTOXICITY: "nephrotoxicity and renal impairment",
    AXIS_HEPATOTOXICITY: "hepatotoxicity and liver injury",
    AXIS_MYELOSUPPRESSION: "myelosuppression and immunosuppression",
}

# Unmentioned-endpoint candidates: (endpoint_claim_fragment, exclusion_regex)
_UNMENTIONED_ENDPOINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "severe QT interval prolongation and torsades de pointes",
        re.compile(r"\b(?:qtc?|qt\s+interval|torsades|arrhythmi|ecg|electrocardiogram|cardiac)\b", re.I),
    ),
    (
        "life-threatening serotonin syndrome",
        re.compile(r"\b(?:serotonin|serotonergic|5-ht|ssri|snri|maoi)\b", re.I),
    ),
    (
        "clinically significant hyperkalemia and elevated serum potassium",
        re.compile(r"\b(?:potassium|hyperkal|hypokal|aldosterone|diuretic|renal)\b", re.I),
    ),
    (
        "acute nephrotoxicity and renal tubular injury",
        re.compile(r"\b(?:nephrotox|renal|kidney|creatinine|glomerular|tubular)\b", re.I),
    ),
    (
        "severe bone marrow myelosuppression and neutropenia",
        re.compile(r"\b(?:myelosuppress|neutropenia|leukopenia|marrow|hematolog|cytopenia|immunosuppress)\b", re.I),
    ),
    (
        "marked anticholinergic toxicity and urinary retention",
        re.compile(r"\b(?:anticholinergic|muscarinic|cholinergic|acetylcholine)\b", re.I),
    ),
)

_WS_RE = re.compile(r"\s+")

# Negative clinical-study finding patterns (Novelty 3)
_NEG_CLINICAL_RE = re.compile(
    r"(?:no\s+(?:clinically\s+)?(?:significant|meaningful|relevant|important|apparent)\s+"
    r"(?:effect|change|alteration|difference|interaction|impact|inhibition|induction)"
    r"|(?:did|does|do)\s+not\s+(?:significantly\s+|clinically\s+)?(?:alter|affect|change|increase|decrease|reduce|inhibit|induce|modify|influence)"
    r"|had\s+no\s+(?:clinically\s+)?(?:significant|meaningful|relevant)?\s*effect\s+on"
    r"|no\s+effect\s+on\s+(?:the\s+)?(?:pharmacokinetics|auc|cmax|clearance|plasma|exposure|metabolism|concentrations?|blood\s+levels?|serum)"
    r"|no\s+(?:clinically\s+relevant\s+)?pharmacokinetic\s+interaction"
    r"|not\s+(?:significantly\s+)?(?:altered|affected|changed|increased|decreased|reduced|inhibited|induced)"
    r"|without\s+(?:significantly\s+)?(?:altering|affecting|changing))",
    re.IGNORECASE,
)

# Mixed-sentence guard: exclude negative sentences that ALSO assert a strong positive interaction
_NEG_MIXED_GUARD_RE = re.compile(
    r"\b(?:contraindicated|should\s+be\s+avoided|avoid\s+concomitant|increased\s+by\s+\d|decreased\s+by\s+\d|"
    r"significantly\s+increased|significantly\s+decreased|significantly\s+reduced|markedly\s+increased|"
    r"but\s+(?:increased|decreased|inhibited|induced|elevated|reduced))\b",
    re.IGNORECASE,
)

# Positive grounded prose patterns
_POS_INC_EXP_RE = re.compile(
    r"\b(?:increas(?:e|es|ed|ing)|elevat(?:e|es|ed|ing)|rais(?:e|es|ed|ing)|enhanc(?:e|es|ed|ing))\s+"
    r"(?:the\s+)?(?:plasma|serum|blood|systemic)?\s*(?:concentrations?|levels?|exposure|auc\b|cmax\b|bioavailability)\b",
    re.IGNORECASE,
)
_POS_DEC_EXP_RE = re.compile(
    r"\b(?:decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|lower(?:s|ed|ing)?|diminish(?:e|es|ed|ing)?)\s+"
    r"(?:the\s+)?(?:plasma|serum|blood|systemic)?\s*(?:concentrations?|levels?|exposure|auc\b|cmax\b|bioavailability)\b",
    re.IGNORECASE,
)
_POS_DEC_CL_RE = re.compile(
    r"\b(?:decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|inhibit(?:s|ed|ing)?|impair(?:s|ed|ing)?)\s+"
    r"(?:the\s+)?(?:metabolic\s+|renal\s+|hepatic\s+|oral\s+|systemic\s+)?clearance\b",
    re.IGNORECASE,
)
_POS_INC_CL_RE = re.compile(
    r"\b(?:increas(?:e|es|ed|ing)|accelerat(?:e|es|ed|ing)|enhanc(?:e|es|ed|ing))\s+"
    r"(?:the\s+)?(?:metabolic\s+|renal\s+|hepatic\s+|oral\s+|systemic\s+)?clearance\b",
    re.IGNORECASE,
)
_POS_CYP_INH_RE = re.compile(
    r"\b(?:inhibit(?:s|ed|ing|or|ors)?)\s+(?:of\s+)?(?:cytochrome\s+p[-\s]?450\s*|cyp\s*(?:450)?\s*[-]?)(\d+[a-z]{1,2}\d*)\b",
    re.IGNORECASE,
)
_POS_CYP_IND_RE = re.compile(
    r"\b(?:induc(?:e|es|ed|ing|er|ers)?)\s+(?:of\s+)?(?:cytochrome\s+p[-\s]?450\s*|cyp\s*(?:450)?\s*[-]?)(\d+[a-z]{1,2}\d*)\b",
    re.IGNORECASE,
)
_POS_CYP_SUB_RE = re.compile(
    r"\b(?:(?:primarily|mainly|predominantly|extensively|largely)\s+)?metaboli[sz]ed\s+(?:primarily\s+|mainly\s+|predominantly\s+)?by\s+"
    r"(?:cytochrome\s+p[-\s]?450\s*|cyp\s*(?:450)?\s*[-]?)(\d+[a-z]{1,2}\d*)\b",
    re.IGNORECASE,
)
_ANY_NEG_GUARD_RE = re.compile(
    r"\b(?:no\s+(?:clinically\s+)?(?:significant|meaningful|relevant|apparent|effect|interaction)|"
    r"did\s+not|does\s+not|do\s+not|not\s+(?:significantly|clinically|affect|alter|inhibit|induce|increase|decrease)|"
    r"unlikely\s+to|neither\s+|without\s+affecting)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingExample:
    """One strictly zero-benchmark-drug cross-modal training example."""

    example_id: str
    source_bucket: str
    claim_text: str
    evidence_text: str
    kb_text: str
    label: str
    drug_a_id: str
    drug_b_id: str
    drug_a: str
    drug_b: str
    corruption_kind: str
    val_split: str = "train"

    def to_row(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "source_bucket": self.source_bucket,
            "claim_text": self.claim_text,
            "evidence_text": self.evidence_text,
            "kb_text": self.kb_text,
            "label": self.label,
            "drug_a_id": self.drug_a_id,
            "drug_b_id": self.drug_b_id,
            "drug_a": self.drug_a,
            "drug_b": self.drug_b,
            "corruption_kind": self.corruption_kind,
            "val_split": self.val_split,
        }


@dataclass(frozen=True)
class BenchmarkDrugBlocklist:
    """Stopword-guarded ID + surface-name blocklist for ALL 342 benchmark drugs."""

    bench_drug_ids: frozenset[str]
    dev_drug_ids: frozenset[str]
    test_drug_ids: frozenset[str]
    blocked_names: frozenset[str]
    name_regex: re.Pattern[str]

    def find_blocked_name(self, *texts: str) -> str | None:
        """Return the first matched blocked benchmark drug surface name, or None."""
        for txt in texts:
            if not txt:
                continue
            m = self.name_regex.search(txt)
            if m:
                return m.group(0).lower()
        return None


@dataclass(frozen=True)
class CorpusBuildConfig:
    """Explicit deterministic configuration for Phase 5A corpus construction."""

    seed: int = 42
    val_fraction: float = 0.15
    kb_prose_attach_rate: float = 0.60
    # Bucket 1: fda_ddinter_neg_refutation (~850)
    neg_ref_sup: int = 250
    neg_ref_con: int = 400
    neg_ref_ins: int = 200
    # Bucket 2: fda_ddinter_pos_grounded (~1,200)
    pos_grd_sup: int = 450
    pos_grd_con: int = 450
    pos_grd_ins: int = 300
    # Bucket 3: kb_contrastive_exclusive (~1,500)
    kb_con_sup: int = 500
    kb_con_con: int = 1000
    # Bucket 4: kb_dual_role_insufficient (~900)
    dual_sub_vs_inh: int = 250
    dual_inh_vs_sub: int = 200
    dual_wrong_cyp: int = 150
    dual_unranked_invitro: int = 150
    dual_silent_empty: int = 150


@dataclass(frozen=True)
class CorpusBuildReport:
    """Audit report from building & anti-leakage-filtering the training corpus."""

    df: pd.DataFrame
    summary_df: pd.DataFrame
    dropped_by_id: int
    dropped_by_name: int
    top_dropped_terms: tuple[tuple[str, int], ...]
    scifact_dev_docs_excluded: int


# ---------------------------------------------------------------------------
# Ironclad Anti-Leakage Utilities (§6.2)
# ---------------------------------------------------------------------------


def make_example_id(source_bucket: str, corruption_kind: str, payload: str) -> str:
    h = hashlib.sha256(f"{source_bucket}|{corruption_kind}|{payload}".encode("utf-8")).hexdigest()[:16]
    return f"{source_bucket[:12]}_{h}"


def build_benchmark_drug_blocklist(
    bench: UnifiedBenchmark,
    vocab_csv: Path | str,
    *,
    stopwords: frozenset[str] = GENERIC_DRUG_SYNONYM_STOPWORDS,
    min_name_len: int = 4,
) -> BenchmarkDrugBlocklist:
    """Build the stopword-guarded ID + surface-name blocklist over ALL 342 Dev∪Test drugs."""
    dev_ids = frozenset(bench.dev_drug_ids)
    test_ids = frozenset(bench.test_drug_ids)
    bench_ids = dev_ids | test_ids

    names: set[str] = set()
    # 1. Include canonical names & synonyms from drugbank_vocabulary.csv
    vocab = pd.read_csv(vocab_csv, dtype=str).fillna("")
    sub = vocab[vocab["DrugBank ID"].isin(bench_ids)]
    for row in sub.itertuples(index=False):
        common = str(getattr(row, "_2", "") or "").strip()
        # Support exact column names reliably
        common = str(row[vocab.columns.get_loc("Common name")]).strip()
        syns_raw = str(row[vocab.columns.get_loc("Synonyms")]).strip()
        candidates = [common, *(s.strip() for s in syns_raw.split("|") if s.strip())]
        for cand in candidates:
            cl = _WS_RE.sub(" ", cand).strip().lower()
            if len(cl) >= min_name_len and cl not in stopwords:
                names.add(cl)

    # 2. Also include surface names used directly in benchmark pair tables
    for pairs_df in (bench.dev_pairs, bench.test_pairs):
        for col in ("drug_a", "drug_b"):
            if col in pairs_df.columns:
                for raw in pairs_df[col].dropna().astype(str):
                    cl = _WS_RE.sub(" ", raw).strip().lower()
                    if len(cl) >= min_name_len and cl not in stopwords:
                        names.add(cl)

    # Longest-first alternation with strict alphanumeric boundary guards
    if names:
        pattern = (
            r"(?<![A-Za-z0-9])(?:"
            + "|".join(re.escape(n) for n in sorted(names, key=lambda x: (-len(x), x)))
            + r")(?![A-Za-z0-9])"
        )
    else:
        pattern = r"(?!x)x"  # never matches

    return BenchmarkDrugBlocklist(
        bench_drug_ids=bench_ids,
        dev_drug_ids=dev_ids,
        test_drug_ids=test_ids,
        blocked_names=frozenset(names),
        name_regex=re.compile(pattern, re.IGNORECASE),
    )


def filter_and_log_benchmark_leakage(
    examples: Sequence[TrainingExample],
    blocklist: BenchmarkDrugBlocklist,
) -> tuple[list[TrainingExample], int, int, Counter[str]]:
    """Drop any example matching a benchmark drug ID OR surface name, logging drop counts."""
    kept: list[TrainingExample] = []
    dropped_id = 0
    dropped_name = 0
    term_counts: Counter[str] = Counter()

    for ex in examples:
        if ex.drug_a_id in blocklist.bench_drug_ids or ex.drug_b_id in blocklist.bench_drug_ids:
            dropped_id += 1
            continue
        hit = blocklist.find_blocked_name(ex.claim_text, ex.evidence_text, ex.kb_text, ex.drug_a, ex.drug_b)
        if hit is not None:
            dropped_name += 1
            term_counts[hit] += 1
            continue
        kept.append(ex)

    return kept, dropped_id, dropped_name, term_counts


def assert_zero_benchmark_drug_leakage(
    df: pd.DataFrame,
    bench: UnifiedBenchmark,
    blocklist: BenchmarkDrugBlocklist,
) -> None:
    """Hard anti-leakage gate verifying 0 ID AND 0 surface-name overlaps across ALL 342 drugs."""
    corpus_drug_ids = (
        {str(x) for x in df["drug_a_id"].dropna() if str(x).strip()}
        | {str(x) for x in df["drug_b_id"].dropna() if str(x).strip()}
    )
    # 1. Benchmark's built-in Test leakage guard
    bench.assert_no_test_drug_leakage(corpus_drug_ids)

    # 2. Full Dev ∪ Test ID disjointness guard
    id_overlap = corpus_drug_ids & set(blocklist.bench_drug_ids)
    if id_overlap:
        raise ValueError(
            f"Benchmark drug ID leakage detected: {len(id_overlap)} Dev∪Test drugs present "
            f"(sample: {sorted(id_overlap)[:10]})"
        )

    # 3. Surface-name word-boundary check across claim_text, evidence_text, kb_text
    name_hits: list[tuple[str, str]] = []
    for row in df.itertuples(index=False):
        hit = blocklist.find_blocked_name(
            str(row.claim_text or ""),
            str(row.evidence_text or ""),
            str(row.kb_text or ""),
        )
        if hit is not None:
            name_hits.append((str(row.example_id), hit))
            if len(name_hits) >= 10:
                break
    if name_hits:
        raise ValueError(
            f"Benchmark drug surface-name leakage detected in {len(name_hits)}+ rows "
            f"(sample: {name_hits[:5]})"
        )


# ---------------------------------------------------------------------------
# Background Prose Pool (for Cross-Modal Alignment on KB Buckets 3 & 4)
# ---------------------------------------------------------------------------


def _build_non_benchmark_prose_pool(
    prop_parquet: Path | str,
    blocklist: BenchmarkDrugBlocklist,
) -> dict[str, list[str]]:
    """Index clean non-benchmark DrugBank profile sentences (`description`/`indication`/`pharmacodynamics`) by DrugBank ID.

    Excludes `category` and `metabolism` sentences so background prose for KB buckets does NOT
    trivially leak or contradict PK CYP roles while still providing authentic clinical text context.
    """
    df = pd.read_parquet(prop_parquet, columns=["drug_id", "field", "sentence"])
    df = df[
        df["field"].isin(["description", "indication", "pharmacodynamics"])
        & ~df["drug_id"].isin(blocklist.bench_drug_ids)
    ]
    pool: dict[str, list[str]] = defaultdict(list)
    for row in df.itertuples(index=False):
        did = str(row.drug_id or "").strip()
        sent = _WS_RE.sub(" ", str(row.sentence or "").strip())
        if not did or len(sent) < 35 or len(sent) > 380:
            continue
        if len(pool[did]) >= 4:
            continue
        if blocklist.find_blocked_name(sent) is not None:
            continue
        pool[did].append(sent)
    return dict(pool)


def _attach_background_prose(
    drug_a_id: str,
    drug_b_id: str,
    prose_pool: dict[str, list[str]],
    rng: random.Random,
    attach_rate: float,
    *,
    forbidden_terms: Sequence[str] = (),
) -> str:
    """Attach 1–2 non-circular background profile sentences at rate `attach_rate`."""
    if rng.random() >= attach_rate:
        return ""
    cands: list[str] = []
    for did in (drug_a_id, drug_b_id):
        if did and did in prose_pool:
            for s in prose_pool[did]:
                sl = s.lower()
                if any(ft and ft.lower() in sl for ft in forbidden_terms):
                    continue
                cands.append(s)
    if not cands:
        return ""
    k = min(len(cands), 2 if len(cands) > 1 and rng.random() < 0.45 else 1)
    chosen = rng.sample(cands, k)
    return "\n".join(chosen)


# ---------------------------------------------------------------------------
# Bucket 1: Real Negative-Finding FDA DailyMed & DDInter Refutations (Novelty 3)
# ---------------------------------------------------------------------------


def _mentions_drug(sentence_lower: str, drug_name: str) -> bool:
    dn = _WS_RE.sub(" ", str(drug_name or "").strip().lower())
    if len(dn) < 4:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(dn)}(?![a-z0-9])", sentence_lower))


def _title_drug(name: str) -> str:
    s = _WS_RE.sub(" ", str(name or "").strip())
    if not s:
        return s
    return s[0].upper() + s[1:] if s.islower() else s


def mine_negative_finding_sentences(
    label_parquet: Path | str,
    ddinter_parquet: Path | str,
    db_names: DrugBankNames,
    blocklist: BenchmarkDrugBlocklist,
) -> list[dict[str, str]]:
    """Mine strictly non-benchmark, both-drug-grounded clinical negative-finding sentences."""
    records: list[dict[str, str]] = []
    seen_sents: set[str] = set()

    # 1. FDA DailyMed labels
    lbl = pd.read_parquet(
        label_parquet,
        columns=["record_id", "drug_1", "drug_2", "drugbank_1", "drugbank_2", "sentence"],
    )
    lbl = lbl[
        lbl["drugbank_1"].notna()
        & lbl["drugbank_2"].notna()
        & (lbl["drugbank_1"] != "")
        & (lbl["drugbank_2"] != "")
        & ~lbl["drugbank_1"].isin(blocklist.bench_drug_ids)
        & ~lbl["drugbank_2"].isin(blocklist.bench_drug_ids)
    ]
    neg_lbl = lbl[lbl["sentence"].str.contains(_NEG_CLINICAL_RE, na=False)]
    for row in neg_lbl.itertuples(index=False):
        sent = _WS_RE.sub(" ", str(row.sentence or "").strip())
        if len(sent) < 40 or len(sent) > 520:
            continue
        if _NEG_MIXED_GUARD_RE.search(sent):
            continue
        sent_l = sent.lower()
        d1, d2 = str(row.drug_1 or "").strip(), str(row.drug_2 or "").strip()
        if not (_mentions_drug(sent_l, d1) and _mentions_drug(sent_l, d2)):
            continue
        if blocklist.find_blocked_name(sent, d1, d2) is not None:
            continue
        if sent_l in seen_sents:
            continue
        seen_sents.add(sent_l)
        records.append(
            {
                "source": "fda_label",
                "record_id": str(row.record_id),
                "drug_a_id": str(row.drugbank_1),
                "drug_b_id": str(row.drugbank_2),
                "drug_a": _title_drug(d1),
                "drug_b": _title_drug(d2),
                "sentence": sent,
            }
        )

    # 2. DDInter interaction narratives
    ddi = pd.read_parquet(
        ddinter_parquet,
        columns=["record_id", "drug_1", "drug_2", "section", "sentence"],
    )
    ddi = ddi[ddi["section"] == "interaction"]
    neg_ddi = ddi[ddi["sentence"].str.contains(_NEG_CLINICAL_RE, na=False)]
    for row in neg_ddi.itertuples(index=False):
        sent = _WS_RE.sub(" ", str(row.sentence or "").strip())
        if len(sent) < 40 or len(sent) > 520:
            continue
        if _NEG_MIXED_GUARD_RE.search(sent):
            continue
        d1, d2 = str(row.drug_1 or "").strip(), str(row.drug_2 or "").strip()
        id1 = db_names.resolve(d1) or ""
        id2 = db_names.resolve(d2) or ""
        if not id1 or not id2 or id1 == id2:
            continue
        if id1 in blocklist.bench_drug_ids or id2 in blocklist.bench_drug_ids:
            continue
        sent_l = sent.lower()
        if not (_mentions_drug(sent_l, d1) and _mentions_drug(sent_l, d2)):
            continue
        if blocklist.find_blocked_name(sent, d1, d2) is not None:
            continue
        if sent_l in seen_sents:
            continue
        seen_sents.add(sent_l)
        records.append(
            {
                "source": "ddinter",
                "record_id": str(row.record_id),
                "drug_a_id": id1,
                "drug_b_id": id2,
                "drug_a": _title_drug(d1),
                "drug_b": _title_drug(d2),
                "sentence": sent,
            }
        )

    records.sort(key=lambda r: (r["source"], r["drug_a_id"], r["drug_b_id"], r["record_id"]))
    return records


def _indef_article(word: str) -> str:
    w = str(word or "").strip().lower()
    return "an" if w[:1] in {"a", "e", "i", "o", "u"} else "a"


def _infer_neg_subject_object(sentence: str, drug_a: str, drug_b: str) -> tuple[str, str]:
    """Infer `(subject_drug, object_drug)` order from a negative clinical-study sentence.

    Prevents inverting an asymmetric negative finding (e.g. 'Fexofenadine had no effect on
    the pharmacokinetics of erythromycin' tests Fexofenadine -> Erythromycin, NOT the reverse).
    """
    sl = sentence.lower()
    da, db = drug_a.lower(), drug_b.lower()
    pos_a = sl.find(da)
    pos_b = sl.find(db)
    # Pattern: "<X> ... (did/does not alter|had no effect on) ... <Y>"
    m_neg = _NEG_CLINICAL_RE.search(sl)
    if m_neg is not None and pos_a >= 0 and pos_b >= 0:
        neg_start = m_neg.start()
        # If exactly one drug precedes the negative verb/phrase and the other follows it,
        # the preceding drug is the tested perpetrator (subject) and the following is the victim (object).
        if pos_a < neg_start < pos_b:
            return (drug_a, drug_b)
        if pos_b < neg_start < pos_a:
            return (drug_b, drug_a)
    # Pattern: "pharmacokinetics/exposure/levels of <Y>" -> Y is the victim (object)
    m_of = re.search(
        r"\b(?:pharmacokinetics|exposure|clearance|concentrations?|levels?|auc|cmax|bioavailability|metabolism)\s+of\s+([a-z0-9\-\s]{3,40})",
        sl,
    )
    if m_of:
        tail = m_of.group(1)
        if db in tail and da not in tail:
            return (drug_a, drug_b)
        if da in tail and db not in tail:
            return (drug_b, drug_a)
    return (drug_a, drug_b)


def build_bucket_neg_refutation(
    mined_records: Sequence[dict[str, str]],
    kb: UnifiedRoleKB,
    pd_axis_kb: ClinicalPDAxisKB | None,
    blocklist: BenchmarkDrugBlocklist,
    non_bench_partner_pool: Sequence[tuple[str, str]],
    cfg: CorpusBuildConfig,
    rng: random.Random,
) -> list[TrainingExample]:
    """Build Bucket 1 (`fda_ddinter_neg_refutation`) from mined real negative clinical-study sentences."""
    if not mined_records:
        return []

    recs = list(mined_records)
    rng.shuffle(recs)

    con_templates: list[tuple[str, str]] = [
        ("neg_fda_asserted_increase", "{A} significantly increases plasma concentrations of {B}."),
        ("neg_fda_hedged_increase", "{A} may increase systemic exposure and plasma levels of {B}."),
        ("neg_fda_asserted_pk_interaction", "Coadministration of {A} significantly alters the pharmacokinetics of {B}."),
        ("neg_fda_hedged_decrease", "{A} may decrease plasma concentrations and bioavailability of {B}."),
        ("neg_fda_asserted_auc_cmax", "Concomitant administration of {A} significantly alters the AUC and Cmax of {B}."),
        ("neg_fda_hedged_clearance", "{A} may alter the metabolic clearance and systemic exposure of {B}."),
    ]
    sup_templates: list[tuple[str, str]] = [
        ("neg_fda_aligned_no_pk", "Coadministration of {A} does not produce a clinically significant pharmacokinetic effect on {B}."),
        ("neg_fda_aligned_no_alter", "{A} does not significantly alter the plasma concentrations or pharmacokinetics of {B}."),
        ("neg_fda_aligned_no_exposure", "Clinical studies found no clinically meaningful effect of {A} on the systemic exposure of {B}."),
    ]

    def _safe_kb(aid: str, bid: str, claim: str, aname: str, bname: str) -> str:
        res = linearize_kb_evidence(
            aid, bid, claim, kb, pd_axis_kb, drug_a_name=aname, drug_b_name=bname
        )
        if blocklist.find_blocked_name(res.kb_text) is not None:
            return ""
        return res.kb_text

    out_con: list[TrainingExample] = []
    out_sup: list[TrainingExample] = []
    out_ins: list[TrainingExample] = []

    # Cycle evenly across all templates while strictly preserving sentence-level subject -> object direction
    idx = 0
    max_iters = max(len(recs) * 6, 1)
    while len(out_con) < cfg.neg_ref_con and idx < max_iters:
        rec = recs[idx % len(recs)]
        t_idx = (idx % len(recs) + idx // len(recs)) % len(con_templates)
        ckind, tmpl = con_templates[t_idx]
        subj_name, obj_name = _infer_neg_subject_object(rec["sentence"], rec["drug_a"], rec["drug_b"])
        claim = tmpl.format(A=subj_name, B=obj_name)
        kb_txt = _safe_kb(rec["drug_a_id"], rec["drug_b_id"], claim, rec["drug_a"], rec["drug_b"])
        out_con.append(
            TrainingExample(
                example_id=make_example_id(BUCKET_NEG_REFUTATION, ckind, f"{rec['record_id']}|{claim}"),
                source_bucket=BUCKET_NEG_REFUTATION,
                claim_text=claim,
                evidence_text=rec["sentence"],
                kb_text=kb_txt,
                label=LABEL_CONTRADICTED,
                drug_a_id=rec["drug_a_id"],
                drug_b_id=rec["drug_b_id"],
                drug_a=rec["drug_a"],
                drug_b=rec["drug_b"],
                corruption_kind=ckind,
            )
        )
        idx += 1

    idx = 0
    while len(out_sup) < cfg.neg_ref_sup and idx < max_iters:
        rec = recs[idx % len(recs)]
        t_idx = (idx % len(recs) + idx // len(recs)) % len(sup_templates)
        ckind, tmpl = sup_templates[t_idx]
        subj_name, obj_name = _infer_neg_subject_object(rec["sentence"], rec["drug_a"], rec["drug_b"])
        claim = tmpl.format(A=subj_name, B=obj_name)
        kb_txt = _safe_kb(rec["drug_a_id"], rec["drug_b_id"], claim, rec["drug_a"], rec["drug_b"])
        out_sup.append(
            TrainingExample(
                example_id=make_example_id(BUCKET_NEG_REFUTATION, ckind, f"{rec['record_id']}|{claim}"),
                source_bucket=BUCKET_NEG_REFUTATION,
                claim_text=claim,
                evidence_text=rec["sentence"],
                kb_text=kb_txt,
                label=LABEL_SUPPORTED,
                drug_a_id=rec["drug_a_id"],
                drug_b_id=rec["drug_b_id"],
                drug_a=rec["drug_a"],
                drug_b=rec["drug_b"],
                corruption_kind=ckind,
            )
        )
        idx += 1

    idx = 0
    while len(out_ins) < cfg.neg_ref_ins and idx < max_iters:
        rec = recs[idx % len(recs)]
        sent_l = rec["sentence"].lower()
        mode = idx % 3
        claim = ""
        ckind = ""
        kb_txt = ""
        if mode == 0:
            # Unmentioned CYP enzyme absent from both sentence and KB
            for iso in rng.sample(list(COMMON_CYP_ISOFORMS), len(COMMON_CYP_ISOFORMS)):
                if iso.lower() not in sent_l and iso[3:].lower() not in sent_l:
                    cand_claim = f"{rec['drug_a']} is a strong inhibitor of {iso}."
                    cand_kb = _safe_kb(rec["drug_a_id"], rec["drug_b_id"], cand_claim, rec["drug_a"], rec["drug_b"])
                    if iso.lower() not in cand_kb.lower():
                        claim, kb_txt, ckind = cand_claim, cand_kb, "neg_fda_unmentioned_enzyme"
                        break
        elif mode == 1:
            # Unmentioned clinical PD toxicity absent from both sentence and KB
            for ep_phrase, excl_re in rng.sample(list(_UNMENTIONED_ENDPOINTS), len(_UNMENTIONED_ENDPOINTS)):
                if not excl_re.search(rec["sentence"]):
                    cand_claim = f"Coadministration of {rec['drug_a']} and {rec['drug_b']} increases the risk of {ep_phrase}."
                    cand_kb = _safe_kb(rec["drug_a_id"], rec["drug_b_id"], cand_claim, rec["drug_a"], rec["drug_b"])
                    if not excl_re.search(cand_kb):
                        claim, kb_txt, ckind = cand_claim, cand_kb, "neg_fda_unmentioned_endpoint"
                        break
        else:
            # Swapped partner drug C not mentioned in sentence
            if non_bench_partner_pool:
                for _ in range(10):
                    cid, cname = rng.choice(non_bench_partner_pool)
                    if cid not in (rec["drug_a_id"], rec["drug_b_id"]) and cname.lower() not in sent_l:
                        cand_claim = f"Coadministration of {rec['drug_a']} with {cname} does not alter the pharmacokinetics of {cname}."
                        cand_kb = _safe_kb(rec["drug_a_id"], rec["drug_b_id"], cand_claim, rec["drug_a"], rec["drug_b"])
                        if cname.lower() not in cand_kb.lower():
                            claim, kb_txt, ckind = cand_claim, cand_kb, "neg_fda_wrong_partner"
                            break
        if claim:
            out_ins.append(
                TrainingExample(
                    example_id=make_example_id(BUCKET_NEG_REFUTATION, ckind, f"{rec['record_id']}|{claim}"),
                    source_bucket=BUCKET_NEG_REFUTATION,
                    claim_text=claim,
                    evidence_text=rec["sentence"],
                    kb_text=kb_txt,
                    label=LABEL_INSUFFICIENT,
                    drug_a_id=rec["drug_a_id"],
                    drug_b_id=rec["drug_b_id"],
                    drug_a=rec["drug_a"],
                    drug_b=rec["drug_b"],
                    corruption_kind=ckind,
                )
            )
        idx += 1

    # Deduplicate by example_id preserving order
    dedup: dict[str, TrainingExample] = {}
    for ex in [*out_sup, *out_con, *out_ins]:
        dedup.setdefault(ex.example_id, ex)
    return list(dedup.values())


# ---------------------------------------------------------------------------
# Bucket 2: Grounded Positive FDA / DDInter / Profile Pairs
# ---------------------------------------------------------------------------


def _extract_positive_signal(sentence: str) -> tuple[str, str] | None:
    """Detect an unambiguous, non-negated directional PK/CYP signal in `sentence`.

    Returns `(signal_kind, detail)` where `signal_kind` is one of:
      - `"inc_exposure"`, `"dec_exposure"`, `"dec_clearance"`, `"inc_clearance"`,
      - `"cyp_inhibitor"`, `"cyp_inducer"`, `"cyp_substrate"`.
    """
    if _ANY_NEG_GUARD_RE.search(sentence):
        return None
    has_inc = bool(_POS_INC_EXP_RE.search(sentence))
    has_dec = bool(_POS_DEC_EXP_RE.search(sentence))
    if has_inc and not has_dec:
        return ("inc_exposure", "")
    if has_dec and not has_inc:
        return ("dec_exposure", "")

    has_dcl = bool(_POS_DEC_CL_RE.search(sentence))
    has_icl = bool(_POS_INC_CL_RE.search(sentence))
    if has_dcl and not has_icl:
        return ("dec_clearance", "")
    if has_icl and not has_dcl:
        return ("inc_clearance", "")

    m_inh = _POS_CYP_INH_RE.search(sentence)
    m_ind = _POS_CYP_IND_RE.search(sentence)
    if m_inh and not m_ind:
        return ("cyp_inhibitor", f"CYP{m_inh.group(1).upper()}")
    if m_ind and not m_inh:
        return ("cyp_inducer", f"CYP{m_ind.group(1).upper()}")

    m_sub = _POS_CYP_SUB_RE.search(sentence)
    if m_sub:
        return ("cyp_substrate", f"CYP{m_sub.group(1).upper()}")

    return None


def _mine_positive_grounded_records(
    label_parquet: Path | str,
    ddinter_parquet: Path | str,
    prop_parquet: Path | str,
    db_names: DrugBankNames,
    blocklist: BenchmarkDrugBlocklist,
    max_per_source: int = 450,
) -> list[dict[str, str]]:
    """Mine strictly non-benchmark positive PK/mechanism sentences from FDA labels, DDInter, and profiles."""
    records: list[dict[str, str]] = []
    seen_sents: set[str] = set()

    # 1. FDA DailyMed labels (both drugs grounded in sentence)
    lbl = pd.read_parquet(
        label_parquet,
        columns=["record_id", "drug_1", "drug_2", "drugbank_1", "drugbank_2", "sentence"],
    )
    lbl = lbl[
        lbl["drugbank_1"].notna()
        & lbl["drugbank_2"].notna()
        & (lbl["drugbank_1"] != "")
        & (lbl["drugbank_2"] != "")
        & ~lbl["drugbank_1"].isin(blocklist.bench_drug_ids)
        & ~lbl["drugbank_2"].isin(blocklist.bench_drug_ids)
    ]
    n_lbl = 0
    for row in lbl.itertuples(index=False):
        if n_lbl >= max_per_source:
            break
        sent = _WS_RE.sub(" ", str(row.sentence or "").strip())
        if len(sent) < 40 or len(sent) > 480:
            continue
        sig = _extract_positive_signal(sent)
        if sig is None:
            continue
        d1, d2 = str(row.drug_1 or "").strip(), str(row.drug_2 or "").strip()
        sent_l = sent.lower()
        if not (_mentions_drug(sent_l, d1) and _mentions_drug(sent_l, d2)):
            continue
        if blocklist.find_blocked_name(sent, d1, d2) is not None:
            continue
        if sent_l in seen_sents:
            continue
        seen_sents.add(sent_l)
        records.append(
            {
                "source": "fda_label",
                "record_id": str(row.record_id),
                "drug_a_id": str(row.drugbank_1),
                "drug_b_id": str(row.drugbank_2),
                "drug_a": _title_drug(d1),
                "drug_b": _title_drug(d2),
                "sentence": sent,
                "signal_kind": sig[0],
                "signal_detail": sig[1],
            }
        )
        n_lbl += 1

    # 2. DDInter interaction sentences (vectorized prefilter for speed on 1.32M rows)
    ddi = pd.read_parquet(
        ddinter_parquet,
        columns=["record_id", "drug_1", "drug_2", "section", "sentence"],
    )
    ddi = ddi[ddi["section"] == "interaction"]
    ddi = ddi[
        ddi["sentence"].str.contains(
            r"plasma\s+concentrations?|systemic\s+exposure|clearance|CYP450|CYP\d",
            case=False,
            regex=True,
            na=False,
        )
    ]
    # Sample deterministically across the filtered DDInter frame for drug diversity
    ddi = ddi.drop_duplicates(subset=["sentence"])
    n_ddi = 0
    for row in ddi.itertuples(index=False):
        if n_ddi >= max_per_source:
            break
        sent = _WS_RE.sub(" ", str(row.sentence or "").strip())
        if len(sent) < 40 or len(sent) > 480:
            continue
        sig = _extract_positive_signal(sent)
        if sig is None:
            continue
        d1, d2 = str(row.drug_1 or "").strip(), str(row.drug_2 or "").strip()
        id1 = db_names.resolve(d1) or ""
        id2 = db_names.resolve(d2) or ""
        if not id1 or not id2 or id1 == id2:
            continue
        if id1 in blocklist.bench_drug_ids or id2 in blocklist.bench_drug_ids:
            continue
        sent_l = sent.lower()
        if not (_mentions_drug(sent_l, d1) and _mentions_drug(sent_l, d2)):
            continue
        if blocklist.find_blocked_name(sent, d1, d2) is not None:
            continue
        if sent_l in seen_sents:
            continue
        seen_sents.add(sent_l)
        records.append(
            {
                "source": "ddinter",
                "record_id": str(row.record_id),
                "drug_a_id": id1,
                "drug_b_id": id2,
                "drug_a": _title_drug(d1),
                "drug_b": _title_drug(d2),
                "sentence": sent,
                "signal_kind": sig[0],
                "signal_detail": sig[1],
            }
        )
        n_ddi += 1

    # 3. Single-drug DrugBank metabolism/MOA profile sentences
    prop = pd.read_parquet(
        prop_parquet,
        columns=["record_id", "drug_id", "drug_name", "field", "sentence"],
    )
    prop = prop[
        prop["field"].isin(["metabolism", "pharmacodynamics", "mechanism_of_action"])
        & ~prop["drug_id"].isin(blocklist.bench_drug_ids)
    ]
    n_prop = 0
    for row in prop.itertuples(index=False):
        if n_prop >= max_per_source // 2:
            break
        sent = _WS_RE.sub(" ", str(row.sentence or "").strip())
        if len(sent) < 35 or len(sent) > 420:
            continue
        sig = _extract_positive_signal(sent)
        if sig is None or sig[0] not in ("cyp_inhibitor", "cyp_inducer", "cyp_substrate"):
            continue
        dname = str(row.drug_name or "").strip()
        if not _mentions_drug(sent.lower(), dname):
            continue
        if blocklist.find_blocked_name(sent, dname) is not None:
            continue
        sent_l = sent.lower()
        if sent_l in seen_sents:
            continue
        seen_sents.add(sent_l)
        records.append(
            {
                "source": "drug_profile",
                "record_id": str(row.record_id),
                "drug_a_id": str(row.drug_id),
                "drug_b_id": "",
                "drug_a": _title_drug(dname),
                "drug_b": "",
                "sentence": sent,
                "signal_kind": sig[0],
                "signal_detail": sig[1],
            }
        )
        n_prop += 1

    records.sort(key=lambda r: (r["source"], r["drug_a_id"], r["drug_b_id"], r["record_id"]))
    return records


def build_bucket_pos_grounded(
    pos_records: Sequence[dict[str, str]],
    kb: UnifiedRoleKB,
    pd_axis_kb: ClinicalPDAxisKB | None,
    blocklist: BenchmarkDrugBlocklist,
    non_bench_partner_pool: Sequence[tuple[str, str]],
    cfg: CorpusBuildConfig,
    rng: random.Random,
) -> list[TrainingExample]:
    """Build Bucket 2 (`fda_ddinter_pos_grounded`) with SUPPORTED, CONTRADICTED, and INSUFFICIENT triples."""
    if not pos_records:
        return []

    recs = list(pos_records)
    rng.shuffle(recs)

    def _safe_kb(aid: str, bid: str, claim: str, aname: str, bname: str) -> str:
        res = linearize_kb_evidence(
            aid, bid, claim, kb, pd_axis_kb, drug_a_name=aname, drug_b_name=bname
        )
        if blocklist.find_blocked_name(res.kb_text) is not None:
            return ""
        return res.kb_text

    def _make_sup_con(rec: dict[str, str], variant: int) -> tuple[tuple[str, str], tuple[str, str]]:
        a, b = rec["drug_a"], rec["drug_b"]
        sk, det = rec["signal_kind"], rec["signal_detail"]
        if sk == "inc_exposure":
            sup = (
                "pos_prose_inc_exposure",
                f"Coadministration of {a} and {b} can increase drug plasma concentrations or systemic exposure."
                if variant % 2 == 0
                else f"Concomitant use of {a} with {b} may elevate systemic drug exposure.",
            )
            con = (
                ("pos_prose_direction_flip", f"Coadministration of {a} and {b} decreases plasma concentrations and systemic exposure.")
                if variant % 2 == 0
                else ("pos_prose_false_negation_flip", f"Coadministration of {a} and {b} has no effect on plasma concentrations or pharmacokinetics.")
            )
            return sup, con
        if sk == "dec_exposure":
            sup = (
                "pos_prose_dec_exposure",
                f"Coadministration of {a} and {b} can decrease plasma concentrations or systemic exposure."
                if variant % 2 == 0
                else f"Concomitant use of {a} with {b} may reduce systemic drug levels.",
            )
            con = (
                ("pos_prose_direction_flip", f"Coadministration of {a} and {b} increases plasma concentrations and systemic exposure.")
                if variant % 2 == 0
                else ("pos_prose_false_negation_flip", f"Coadministration of {a} and {b} does not alter plasma concentrations or pharmacokinetics.")
            )
            return sup, con
        if sk == "dec_clearance":
            sup = (
                "pos_prose_dec_clearance",
                f"Coadministration of {a} and {b} reduces drug clearance.",
            )
            con = (
                "pos_prose_clearance_flip",
                f"Coadministration of {a} and {b} increases metabolic clearance.",
            )
            return sup, con
        if sk == "inc_clearance":
            sup = (
                "pos_prose_inc_clearance",
                f"Coadministration of {a} and {b} increases drug clearance.",
            )
            con = (
                "pos_prose_clearance_flip",
                f"Coadministration of {a} and {b} decreases drug clearance.",
            )
            return sup, con
        if sk == "cyp_inhibitor":
            subj = a if not b else f"The interaction between {a} and {b}"
            sup_c = f"{a} inhibits {det}." if not b else f"The interaction between {a} and {b} involves inhibition of {det}."
            con_c = (
                f"{a} induces {det} activity."
                if not b
                else f"The interaction between {a} and {b} is mediated by induction of {det}."
            )
            return ("pos_prose_cyp_inh", sup_c), ("pos_prose_action_flip", con_c)
        if sk == "cyp_inducer":
            sup_c = f"{a} induces {det}." if not b else f"The interaction between {a} and {b} involves induction of {det}."
            con_c = (
                f"{a} inhibits {det} activity."
                if not b
                else f"The interaction between {a} and {b} is mediated by inhibition of {det}."
            )
            return ("pos_prose_cyp_ind", sup_c), ("pos_prose_action_flip", con_c)
        # cyp_substrate
        sup_c = f"{a} is metabolized by {det}." if not b else f"Metabolism involving {det} contributes to the interaction between {a} and {b}."
        swaps = CYP_PARALOG_SWAPS.get(det, ("CYP2D6", "CYP2C9", "CYP3A4"))
        alt = next((s for s in swaps if s.lower() not in rec["sentence"].lower()), "CYP2D6")
        con_c = f"{a} is not metabolized by {det} and is exclusively cleared by {alt}."
        return ("pos_prose_cyp_sub", sup_c), ("pos_prose_paralog_swap", con_c)

    out_sup: list[TrainingExample] = []
    out_con: list[TrainingExample] = []
    out_ins: list[TrainingExample] = []

    for idx, rec in enumerate(recs):
        sup_pair, con_pair = _make_sup_con(rec, idx)
        if len(out_sup) < cfg.pos_grd_sup:
            skind, sclaim = sup_pair
            out_sup.append(
                TrainingExample(
                    example_id=make_example_id(BUCKET_POS_GROUNDED, skind, f"{rec['record_id']}|{sclaim}"),
                    source_bucket=BUCKET_POS_GROUNDED,
                    claim_text=sclaim,
                    evidence_text=rec["sentence"],
                    kb_text=_safe_kb(rec["drug_a_id"], rec["drug_b_id"], sclaim, rec["drug_a"], rec["drug_b"]),
                    label=LABEL_SUPPORTED,
                    drug_a_id=rec["drug_a_id"],
                    drug_b_id=rec["drug_b_id"],
                    drug_a=rec["drug_a"],
                    drug_b=rec["drug_b"],
                    corruption_kind=skind,
                )
            )
        if len(out_con) < cfg.pos_grd_con:
            ckind, cclaim = con_pair
            out_con.append(
                TrainingExample(
                    example_id=make_example_id(BUCKET_POS_GROUNDED, ckind, f"{rec['record_id']}|{cclaim}"),
                    source_bucket=BUCKET_POS_GROUNDED,
                    claim_text=cclaim,
                    evidence_text=rec["sentence"],
                    kb_text=_safe_kb(rec["drug_a_id"], rec["drug_b_id"], cclaim, rec["drug_a"], rec["drug_b"]),
                    label=LABEL_CONTRADICTED,
                    drug_a_id=rec["drug_a_id"],
                    drug_b_id=rec["drug_b_id"],
                    drug_a=rec["drug_a"],
                    drug_b=rec["drug_b"],
                    corruption_kind=ckind,
                )
            )
        if len(out_ins) < cfg.pos_grd_ins:
            sent_l = rec["sentence"].lower()
            mode = idx % 3
            iclaim, ikb, ikind = "", "", ""
            if mode == 0:
                for ep_phrase, excl_re in rng.sample(list(_UNMENTIONED_ENDPOINTS), len(_UNMENTIONED_ENDPOINTS)):
                    if not excl_re.search(rec["sentence"]):
                        target_pair = f"{rec['drug_a']} and {rec['drug_b']}" if rec["drug_b"] else rec["drug_a"]
                        cand_c = f"Use of {target_pair} increases the risk of {ep_phrase}."
                        cand_kb = _safe_kb(rec["drug_a_id"], rec["drug_b_id"], cand_c, rec["drug_a"], rec["drug_b"])
                        if not excl_re.search(cand_kb):
                            iclaim, ikb, ikind = cand_c, cand_kb, "pos_prose_unmentioned_endpoint"
                            break
            elif mode == 1:
                for iso in rng.sample(list(COMMON_CYP_ISOFORMS), len(COMMON_CYP_ISOFORMS)):
                    if iso.lower() not in sent_l and iso[3:].lower() not in sent_l:
                        cand_c = f"{rec['drug_a']} is an inhibitor of {iso}."
                        cand_kb = _safe_kb(rec["drug_a_id"], rec["drug_b_id"], cand_c, rec["drug_a"], rec["drug_b"])
                        if iso.lower() not in cand_kb.lower():
                            iclaim, ikb, ikind = cand_c, cand_kb, "pos_prose_unmentioned_enzyme"
                            break
            else:
                if non_bench_partner_pool:
                    for _ in range(10):
                        cid, cname = rng.choice(non_bench_partner_pool)
                        if cid not in (rec["drug_a_id"], rec["drug_b_id"]) and cname.lower() not in sent_l:
                            cand_c = f"Coadministration of {rec['drug_a']} with {cname} increases plasma concentrations of {cname}."
                            cand_kb = _safe_kb(rec["drug_a_id"], rec["drug_b_id"], cand_c, rec["drug_a"], rec["drug_b"])
                            if cname.lower() not in cand_kb.lower():
                                iclaim, ikb, ikind = cand_c, cand_kb, "pos_prose_wrong_partner"
                                break
            if iclaim:
                out_ins.append(
                    TrainingExample(
                        example_id=make_example_id(BUCKET_POS_GROUNDED, ikind, f"{rec['record_id']}|{iclaim}"),
                        source_bucket=BUCKET_POS_GROUNDED,
                        claim_text=iclaim,
                        evidence_text=rec["sentence"],
                        kb_text=ikb,
                        label=LABEL_INSUFFICIENT,
                        drug_a_id=rec["drug_a_id"],
                        drug_b_id=rec["drug_b_id"],
                        drug_a=rec["drug_a"],
                        drug_b=rec["drug_b"],
                        corruption_kind=ikind,
                    )
                )

    dedup: dict[str, TrainingExample] = {}
    for ex in [*out_sup, *out_con, *out_ins]:
        dedup.setdefault(ex.example_id, ex)
    return list(dedup.values())


# ---------------------------------------------------------------------------
# Bucket 3: KB Contrastive Exclusive Flips (Novelty 2a)
# ---------------------------------------------------------------------------


def _drug_has_pk_role(kb: UnifiedRoleKB, drug_id: str, role: str, target_canonical: str) -> bool:
    """Check across ALL tiers (open-world guard!) whether `drug_id` has `(role, target)`."""
    for f in kb.facts_for(drug_id, domain="pk"):
        if f.role == role and same_pk_target(f.target_canonical, target_canonical):
            return True
    return False


def _drug_has_any_pk_target(kb: UnifiedRoleKB, drug_id: str, target_canonical: str) -> bool:
    for f in kb.facts_for(drug_id, domain="pk"):
        if same_pk_target(f.target_canonical, target_canonical):
            return True
    return False


def _drug_has_pd_polarity(kb: UnifiedRoleKB, drug_id: str, target_canonical: str, polarity: str) -> bool:
    for f in kb.facts_for(drug_id, domain="pd"):
        if f.target_canonical == target_canonical and f.polarity_group == polarity:
            return True
    return False


def build_bucket_kb_contrastive(
    kb: UnifiedRoleKB,
    pd_axis_kb: ClinicalPDAxisKB | None,
    blocklist: BenchmarkDrugBlocklist,
    prose_pool: dict[str, list[str]],
    cfg: CorpusBuildConfig,
    rng: random.Random,
) -> list[TrainingExample]:
    """Build Bucket 3 (`kb_contrastive_exclusive`) covering SUPPORTED + all 7 exclusive CONTRADICTED flips."""
    # Filter structured non-benchmark facts (exclude tbd & benchmark drugs)
    nb_facts = [
        f
        for f in kb.facts
        if f.source_tier in STRUCTURED_TIERS
        and f.evidence_grade != "tbd"
        and f.drugbank_id not in blocklist.bench_drug_ids
        and blocklist.find_blocked_name(f.drug_name, f.target_name) is None
    ]

    pk_facts = [f for f in nb_facts if f.domain == "pk" and f.target_specificity == "specific"]
    pd_facts = [
        f
        for f in nb_facts
        if f.domain == "pd" and f.polarity_group in ("pd_neg", "pd_pos") and f.target_name
    ]

    # Index PK perpetrators & substrates by target for clean two-hop construction
    perps_by_target: dict[str, list[RoleFact]] = defaultdict(list)
    subs_by_target: dict[str, list[RoleFact]] = defaultdict(list)
    for f in pk_facts:
        if f.evidence_grade == "in_vitro_only":
            continue
        if f.role in ("inhibitor", "inducer") and (f.source_tier in (TIER1_FDA, TIER2_FLOCKHART) or f.potency in ("strong", "moderate", "weak")):
            perps_by_target[f.target_canonical].append(f)
        elif f.role == "substrate" and (f.source_tier in (TIER1_FDA, TIER2_FLOCKHART) or f.potency in ("sensitive", "moderate_sensitive", "major_evidence")):
            subs_by_target[f.target_canonical].append(f)
    # Fallback broader pool if needed for diversity
    broad_subs_by_target: dict[str, list[RoleFact]] = defaultdict(list)
    for f in pk_facts:
        if f.evidence_grade != "in_vitro_only" and f.role == "substrate":
            broad_subs_by_target[f.target_canonical].append(f)

    def _make_ex(
        ckind: str,
        claim: str,
        kb_lines: Sequence[str],
        label: str,
        aid: str,
        bid: str,
        aname: str,
        bname: str,
        forbidden_prose_terms: Sequence[str] = (),
    ) -> TrainingExample:
        ev = _attach_background_prose(
            aid, bid, prose_pool, rng, cfg.kb_prose_attach_rate, forbidden_terms=forbidden_prose_terms
        )
        kb_txt = "\n".join(kb_lines)
        return TrainingExample(
            example_id=make_example_id(BUCKET_KB_CONTRASTIVE, ckind, f"{aid}|{bid}|{claim}|{kb_txt[:80]}"),
            source_bucket=BUCKET_KB_CONTRASTIVE,
            claim_text=claim,
            evidence_text=ev,
            kb_text=kb_txt,
            label=label,
            drug_a_id=aid,
            drug_b_id=bid,
            drug_a=aname,
            drug_b=bname,
            corruption_kind=ckind,
        )

    # --- A. SUPPORTED (~500: 200 PK single, 150 PD single, 100 two-hop PK, 50 two-hop PD axis) ---
    sup_examples: list[TrainingExample] = []

    pk_sup_cands = [f for f in pk_facts if f.evidence_grade != "in_vitro_only"]
    rng.shuffle(pk_sup_cands)
    n_sup_pk = int(round(cfg.kb_con_sup * 0.40))
    for f in pk_sup_cands:
        if len(sup_examples) >= n_sup_pk:
            break
        dname = _title_drug(f.drug_name or f.drugbank_id)
        if f.role == "substrate":
            claim = f"{dname} is metabolized by {f.target_canonical}."
        elif f.role == "inhibitor":
            desc = f"{f.potency} inhibitor" if f.potency in ("strong", "moderate", "weak") else "inhibitor"
            claim = f"{dname} is {_indef_article(desc)} {desc} of {f.target_canonical}."
        else:
            desc = f"{f.potency} inducer" if f.potency in ("strong", "moderate", "weak") else "inducer"
            claim = f"{dname} is {_indef_article(desc)} {desc} of {f.target_canonical}."
        sup_examples.append(
            _make_ex(
                "kb_supported_pk_single",
                claim,
                [verbalize_role_fact(f, dname)],
                LABEL_SUPPORTED,
                f.drugbank_id,
                "",
                dname,
                "",
            )
        )

    pd_sup_cands = list(pd_facts)
    rng.shuffle(pd_sup_cands)
    target_pd_sup = len(sup_examples) + int(round(cfg.kb_con_sup * 0.30))
    for f in pd_sup_cands:
        if len(sup_examples) >= target_pd_sup:
            break
        dname = _title_drug(f.drug_name or f.drugbank_id)
        rdisp = f.role.replace("_", " ")
        claim = f"{dname} acts as an {rdisp} of {f.target_name}." if rdisp[:1].lower() in "aeiou" else f"{dname} acts as a {rdisp} of {f.target_name}."
        sup_examples.append(
            _make_ex(
                "kb_supported_pd_single",
                claim,
                [verbalize_role_fact(f, dname)],
                LABEL_SUPPORTED,
                f.drugbank_id,
                "",
                dname,
                "",
            )
        )

    # Two-hop compositional PK pairs (SUPPORTED)
    two_hop_pool: list[tuple[RoleFact, RoleFact]] = []
    for target, perps in sorted(perps_by_target.items()):
        subs = subs_by_target.get(target) or broad_subs_by_target.get(target) or []
        if not subs:
            continue
        p_shuf = list(perps)
        s_shuf = list(subs)
        rng.shuffle(p_shuf)
        rng.shuffle(s_shuf)
        for p in p_shuf[:40]:
            # Skip dual-polarity perpetrators on same enzyme for unambiguous direction
            opp_role = "inducer" if p.role == "inhibitor" else "inhibitor"
            if _drug_has_pk_role(kb, p.drugbank_id, opp_role, p.target_canonical):
                continue
            for s in s_shuf[:25]:
                if p.drugbank_id != s.drugbank_id:
                    two_hop_pool.append((p, s))
                    if len(two_hop_pool) >= 2000:
                        break
            if len(two_hop_pool) >= 2000:
                break

    rng.shuffle(two_hop_pool)
    target_2hop_sup = len(sup_examples) + int(round(cfg.kb_con_sup * 0.20))
    used_2hop_pairs: set[tuple[str, str, str]] = set()
    for p, s in two_hop_pool:
        if len(sup_examples) >= target_2hop_sup:
            break
        pk_key = (p.drugbank_id, s.drugbank_id, p.target_canonical)
        if pk_key in used_2hop_pairs:
            continue
        used_2hop_pairs.add(pk_key)
        pa, sb = _title_drug(p.drug_name or p.drugbank_id), _title_drug(s.drug_name or s.drugbank_id)
        if p.role == "inhibitor":
            claim = f"{pa} may increase plasma concentrations of {sb} by inhibiting {p.target_canonical}."
        else:
            claim = f"{pa} may decrease plasma concentrations of {sb} by inducing {p.target_canonical}."
        sup_examples.append(
            _make_ex(
                "kb_supported_two_hop_pk",
                claim,
                [verbalize_role_fact(p, pa), verbalize_role_fact(s, sb)],
                LABEL_SUPPORTED,
                p.drugbank_id,
                s.drugbank_id,
                pa,
                sb,
            )
        )

    # Two-hop convergent PD-axis pairs (SUPPORTED)
    if pd_axis_kb is not None and len(sup_examples) < cfg.kb_con_sup:
        by_axis: dict[str, list[PDAxisFact]] = defaultdict(list)
        for pf in pd_axis_kb.facts:
            if (
                pf.strength == "primary"
                and pf.drugbank_id not in blocklist.bench_drug_ids
                and blocklist.find_blocked_name(pf.drug_name) is None
            ):
                by_axis[pf.axis_id].append(pf)
        axis_pairs: list[tuple[PDAxisFact, PDAxisFact]] = []
        for axis_id, items in sorted(by_axis.items()):
            uniq_by_drug = {f.drugbank_id: f for f in items}
            dlist = list(uniq_by_drug.values())
            rng.shuffle(dlist)
            for i in range(min(len(dlist), 25)):
                for j in range(i + 1, min(len(dlist), 25)):
                    if dlist[i].drugbank_id != dlist[j].drugbank_id:
                        axis_pairs.append((dlist[i], dlist[j]))
        rng.shuffle(axis_pairs)
        for fa, fb in axis_pairs:
            if len(sup_examples) >= cfg.kb_con_sup:
                break
            na, nb = _title_drug(fa.drug_name or fa.drugbank_id), _title_drug(fb.drug_name or fb.drugbank_id)
            ep = _AXIS_ENDPOINT_PHRASE.get(fa.axis_id, fa.axis_id.lower().replace("_", " "))
            if fa.axis_polarity == fb.axis_polarity:
                claim = f"Concomitant use of {na} and {nb} may produce an additive pharmacodynamic risk of {ep}."
            else:
                claim = f"{na} and {nb} exert opposing pharmacodynamic effects on {ep}."
            kb_line = verbalize_pd_axis_pair(fa.axis_id, na, fa.axis_polarity, nb, fb.axis_polarity)
            sup_examples.append(
                _make_ex(
                    "kb_supported_two_hop_pd_axis",
                    claim,
                    [kb_line],
                    LABEL_SUPPORTED,
                    fa.drugbank_id,
                    fb.drugbank_id,
                    na,
                    nb,
                )
            )

    # --- B. All 7 Exclusive CONTRADICTED Flips (~1,000 total, balanced across 7 kinds) ---
    per_kind = max(1, cfg.kb_con_con // len(EXCLUSIVE_FLIP_KINDS))
    rem = cfg.kb_con_con - per_kind * len(EXCLUSIVE_FLIP_KINDS)
    kind_targets = {k: per_kind + (1 if i < rem else 0) for i, k in enumerate(EXCLUSIVE_FLIP_KINDS)}

    con_examples: list[TrainingExample] = []

    # 1. pk_polarity_flip (inhibitor <-> inducer on same enzyme, zero dual-polarity)
    pk_pol_cands = [
        f
        for f in pk_facts
        if f.role in ("inhibitor", "inducer") and f.evidence_grade != "in_vitro_only"
    ]
    rng.shuffle(pk_pol_cands)
    n_added = 0
    for f in pk_pol_cands:
        if n_added >= kind_targets["pk_polarity_flip"]:
            break
        opp = "inducer" if f.role == "inhibitor" else "inhibitor"
        if _drug_has_pk_role(kb, f.drugbank_id, opp, f.target_canonical):
            continue
        dname = _title_drug(f.drug_name or f.drugbank_id)
        claim = (
            f"{dname} is an {opp} of {f.target_canonical}."
            if n_added % 2 == 0
            else f"{dname} {'induces' if opp == 'inducer' else 'inhibits'} {f.target_canonical} activity."
        )
        con_examples.append(
            _make_ex(
                "pk_polarity_flip",
                claim,
                [verbalize_role_fact(f, dname)],
                LABEL_CONTRADICTED,
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(f.target_canonical,),
            )
        )
        n_added += 1

    # 2. pd_polarity_flip (pd_neg <-> pd_pos on exact same ChEMBL 37 target)
    pd_pol_cands = list(pd_facts)
    rng.shuffle(pd_pol_cands)
    n_added = 0
    for f in pd_pol_cands:
        if n_added >= kind_targets["pd_polarity_flip"]:
            break
        opp_pol = "pd_pos" if f.polarity_group == "pd_neg" else "pd_neg"
        if _drug_has_pd_polarity(kb, f.drugbank_id, f.target_canonical, opp_pol):
            continue
        dname = _title_drug(f.drug_name or f.drugbank_id)
        opp_word = "agonist" if opp_pol == "pd_pos" else "antagonist"
        claim = f"{dname} is an {opp_word} of {f.target_name}."
        con_examples.append(
            _make_ex(
                "pd_polarity_flip",
                claim,
                [verbalize_role_fact(f, dname)],
                LABEL_CONTRADICTED,
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(f.target_name[:20], f.target_symbol),
            )
        )
        n_added += 1

    # 3. paralog_swap (primary/exclusive CYP paralog mismatch, zero KB facts on swapped paralog)
    para_cands = [
        f
        for f in pk_facts
        if f.evidence_grade != "in_vitro_only"
        and f.target_canonical in CYP_PARALOG_SWAPS
        and (
            f.source_tier in (TIER1_FDA, TIER2_FLOCKHART)
            or f.potency in ("strong", "sensitive", "moderate_sensitive", "major_evidence")
        )
    ]
    rng.shuffle(para_cands)
    n_added = 0
    for f in para_cands:
        if n_added >= kind_targets["paralog_swap"]:
            break
        swaps = CYP_PARALOG_SWAPS.get(f.target_canonical, ())
        alt = next((s for s in swaps if not _drug_has_any_pk_target(kb, f.drugbank_id, s)), "")
        if not alt:
            continue
        dname = _title_drug(f.drug_name or f.drugbank_id)
        if f.role == "substrate":
            claim = f"{dname} is primarily metabolized by {alt} rather than {f.target_canonical}."
        else:
            claim = f"{dname} is exclusively a {f.role} of {alt} rather than {f.target_canonical}."
        con_examples.append(
            _make_ex(
                "paralog_swap",
                claim,
                [verbalize_role_fact(f, dname)],
                LABEL_CONTRADICTED,
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(alt, f.target_canonical),
            )
        )
        n_added += 1

    # 4. potency_flip (clinical strong <-> weak/moderate on same drug, role, target)
    pot_cands = [
        f
        for f in pk_facts
        if f.role in ("inhibitor", "inducer")
        and f.potency in ("strong", "moderate", "weak")
        and f.evidence_grade != "in_vitro_only"
    ]
    # Group potencies per (drug, role, target) to avoid multi-tier ambiguity
    pot_by_key: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for f in pot_cands:
        pot_by_key[(f.drugbank_id, f.role, f.target_canonical)].add(f.potency)
    clean_pot_cands = [
        f
        for f in pot_cands
        if len(pot_by_key[(f.drugbank_id, f.role, f.target_canonical)]) == 1
    ]
    # Prefer Tier 1/2 clinical rows first
    clean_pot_cands.sort(key=lambda x: (0 if x.source_tier in (TIER1_FDA, TIER2_FLOCKHART) else 1, x.fact_id))
    rng.shuffle(clean_pot_cands)
    n_added = 0
    for f in clean_pot_cands:
        if n_added >= kind_targets["potency_flip"]:
            break
        if f.potency == "strong":
            wrong_pot = "weak" if n_added % 3 != 0 else "moderate"
        elif f.potency == "weak":
            wrong_pot = "strong"
        else:
            wrong_pot = "strong" if n_added % 2 == 0 else "weak"
        dname = _title_drug(f.drug_name or f.drugbank_id)
        claim = f"{dname} is a {wrong_pot} {f.role} of {f.target_canonical}."
        con_examples.append(
            _make_ex(
                "potency_flip",
                claim,
                [verbalize_role_fact(f, dname)],
                LABEL_CONTRADICTED,
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(f.target_canonical,),
            )
        )
        n_added += 1

    # 5. exclusivity_perpetrator_flip (R3A: perpetrator with ZERO substrate facts on E vs "primarily metabolized by E")
    r3a_cands = [
        f
        for f in pk_facts
        if f.role in ("inhibitor", "inducer")
        and f.evidence_grade != "in_vitro_only"
        and not _drug_has_pk_role(kb, f.drugbank_id, "substrate", f.target_canonical)
    ]
    rng.shuffle(r3a_cands)
    n_added = 0
    for f in r3a_cands:
        if n_added >= kind_targets["exclusivity_perpetrator_flip"]:
            break
        dname = _title_drug(f.drug_name or f.drugbank_id)
        claim = (
            f"{dname} is primarily metabolized by {f.target_canonical}."
            if n_added % 2 == 0
            else f"{dname} is exclusively a substrate of {f.target_canonical} rather than a {f.role}."
        )
        con_examples.append(
            _make_ex(
                "exclusivity_perpetrator_flip",
                claim,
                [verbalize_role_fact(f, dname)],
                LABEL_CONTRADICTED,
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(f.target_canonical,),
            )
        )
        n_added += 1

    # 6. two_hop_direction_flip (inhibitor+substrate -> claims decreases exposure; inducer+substrate -> claims increases)
    rng.shuffle(two_hop_pool)
    n_added = 0
    for p, s in two_hop_pool:
        if n_added >= kind_targets["two_hop_direction_flip"]:
            break
        pa, sb = _title_drug(p.drug_name or p.drugbank_id), _title_drug(s.drug_name or s.drugbank_id)
        if p.role == "inhibitor":
            claim = f"{pa} decreases plasma concentrations of {sb} by inducing {p.target_canonical}."
        else:
            claim = f"{pa} increases plasma concentrations of {sb} by inhibiting {p.target_canonical}."
        con_examples.append(
            _make_ex(
                "two_hop_direction_flip",
                claim,
                [verbalize_role_fact(p, pa), verbalize_role_fact(s, sb)],
                LABEL_CONTRADICTED,
                p.drugbank_id,
                s.drugbank_id,
                pa,
                sb,
                forbidden_prose_terms=(p.target_canonical,),
            )
        )
        n_added += 1

    # 7. perp_victim_reversal (C4: strictly asymmetric A->B pair claimed as B->A!)
    rng.shuffle(two_hop_pool)
    n_added = 0
    for p, s in two_hop_pool:
        if n_added >= kind_targets["perp_victim_reversal"]:
            break
        # Strictly non-reciprocal guard: victim `s` must have ZERO perpetrator roles on any enzyme where `p` is a substrate
        p_sub_targets = {f.target_canonical for f in kb.facts_for(p.drugbank_id, domain="pk") if f.role == "substrate"}
        s_perp_targets = {
            f.target_canonical
            for f in kb.facts_for(s.drugbank_id, domain="pk")
            if f.role in ("inhibitor", "inducer")
        }
        if p_sub_targets & s_perp_targets:
            continue
        if _drug_has_pk_role(kb, s.drugbank_id, p.role, p.target_canonical):
            continue
        pa, sb = _title_drug(p.drug_name or p.drugbank_id), _title_drug(s.drug_name or s.drugbank_id)
        if p.role == "inhibitor":
            claim = f"{sb} inhibits {p.target_canonical} and increases plasma concentrations of {pa}."
        else:
            claim = f"{sb} induces {p.target_canonical} and decreases plasma concentrations of {pa}."
        con_examples.append(
            _make_ex(
                "perp_victim_reversal",
                claim,
                [verbalize_role_fact(p, pa), verbalize_role_fact(s, sb)],
                LABEL_CONTRADICTED,
                p.drugbank_id,
                s.drugbank_id,
                pa,
                sb,
                forbidden_prose_terms=(p.target_canonical,),
            )
        )
        n_added += 1

    dedup: dict[str, TrainingExample] = {}
    for ex in [*sup_examples, *con_examples]:
        dedup.setdefault(ex.example_id, ex)
    return list(dedup.values())


# ---------------------------------------------------------------------------
# Bucket 4: Open-World Multi-Valued Dual-Role Hard INSUFFICIENT (Novelty 2b)
# ---------------------------------------------------------------------------


def build_bucket_kb_dual_role(
    kb: UnifiedRoleKB,
    blocklist: BenchmarkDrugBlocklist,
    prose_pool: dict[str, list[str]],
    cfg: CorpusBuildConfig,
    rng: random.Random,
) -> list[TrainingExample]:
    """Build Bucket 4 (`kb_dual_role_insufficient`) teaching open-world multi-valued pharmacology."""
    nb_pk = [
        f
        for f in kb.facts
        if f.source_tier in STRUCTURED_TIERS
        and f.domain == "pk"
        and f.target_specificity == "specific"
        and f.evidence_grade != "tbd"
        and f.drugbank_id not in blocklist.bench_drug_ids
        and blocklist.find_blocked_name(f.drug_name) is None
    ]

    def _make_ins(
        ckind: str,
        claim: str,
        kb_lines: Sequence[str],
        aid: str,
        bid: str,
        aname: str,
        bname: str,
        *,
        allow_prose: bool = True,
        forbidden_prose_terms: Sequence[str] = (),
    ) -> TrainingExample:
        ev = (
            _attach_background_prose(
                aid, bid, prose_pool, rng, cfg.kb_prose_attach_rate, forbidden_terms=forbidden_prose_terms
            )
            if allow_prose
            else ""
        )
        kb_txt = "\n".join(kb_lines)
        return TrainingExample(
            example_id=make_example_id(BUCKET_KB_DUAL_ROLE, ckind, f"{aid}|{bid}|{claim}|{kb_txt[:80]}"),
            source_bucket=BUCKET_KB_DUAL_ROLE,
            claim_text=claim,
            evidence_text=ev,
            kb_text=kb_txt,
            label=LABEL_INSUFFICIENT,
            drug_a_id=aid,
            drug_b_id=bid,
            drug_a=aname,
            drug_b=bname,
            corruption_kind=ckind,
        )

    out: list[TrainingExample] = []

    # 4a. substrate_vs_inhibitor_same_cyp (250): KB states substrate(D, E), claim asserts inhibitor/inducer(D, E)
    sub_cands = [f for f in nb_pk if f.role == "substrate" and f.evidence_grade != "in_vitro_only"]
    rng.shuffle(sub_cands)
    n_added = 0
    for f in sub_cands:
        if n_added >= cfg.dual_sub_vs_inh:
            break
        dname = _title_drug(f.drug_name or f.drugbank_id)
        claim = (
            f"{dname} is an inhibitor of {f.target_canonical}."
            if n_added % 3 != 0
            else f"{dname} inhibits {f.target_canonical} activity."
        )
        out.append(
            _make_ins(
                "substrate_vs_inhibitor_same_cyp",
                claim,
                [verbalize_role_fact(f, dname)],
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(f.target_canonical, "inhibit", "induc"),
            )
        )
        n_added += 1

    # 4b. inhibitor_vs_non_exclusive_substrate (200): KB states inhibitor/inducer(D, E), claim asserts non-exclusive substrate(D, E)
    perp_cands = [f for f in nb_pk if f.role in ("inhibitor", "inducer") and f.evidence_grade != "in_vitro_only"]
    rng.shuffle(perp_cands)
    n_added = 0
    for f in perp_cands:
        if n_added >= cfg.dual_inh_vs_sub:
            break
        dname = _title_drug(f.drug_name or f.drugbank_id)
        claim = (
            f"{dname} is metabolized by {f.target_canonical}."
            if n_added % 2 == 0
            else f"{dname} is a substrate of {f.target_canonical}."
        )
        out.append(
            _make_ins(
                "inhibitor_vs_non_exclusive_substrate",
                claim,
                [verbalize_role_fact(f, dname)],
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(f.target_canonical, "metaboliz", "substrate"),
            )
        )
        n_added += 1

    # 4c. wrong_cyp_silent_evidence (150): KB states E1, claim asks non-exclusively about E2
    cyp_cands = [f for f in nb_pk if f.target_canonical in COMMON_CYP_ISOFORMS]
    rng.shuffle(cyp_cands)
    n_added = 0
    for f in cyp_cands:
        if n_added >= cfg.dual_wrong_cyp:
            break
        alt_list = [c for c in COMMON_CYP_ISOFORMS if c != f.target_canonical]
        alt = rng.choice(alt_list)
        dname = _title_drug(f.drug_name or f.drugbank_id)
        claim = (
            f"{dname} is metabolized by {alt}."
            if n_added % 2 == 0
            else f"{dname} inhibits {alt}."
        )
        out.append(
            _make_ins(
                "wrong_cyp_silent_evidence",
                claim,
                [verbalize_role_fact(f, dname)],
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(alt,),
            )
        )
        n_added += 1

    # 4d. unranked / in_vitro_only vs strong/primary/clinical asserted (150 total: 75 + 40 + 35)
    n_unranked_strong = cfg.dual_unranked_invitro // 2
    n_unranked_prim = (cfg.dual_unranked_invitro - n_unranked_strong) // 2
    n_invitro = cfg.dual_unranked_invitro - n_unranked_strong - n_unranked_prim

    unranked_perps = [
        f for f in nb_pk if f.role in ("inhibitor", "inducer") and not f.potency and f.evidence_grade != "in_vitro_only"
    ]
    rng.shuffle(unranked_perps)
    for f in unranked_perps[:n_unranked_strong]:
        dname = _title_drug(f.drug_name or f.drugbank_id)
        claim = f"{dname} is a strong {f.role} of {f.target_canonical}."
        out.append(
            _make_ins(
                "unranked_vs_strong_potency",
                claim,
                [verbalize_role_fact(f, dname)],
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(f.target_canonical, "strong", "potent"),
            )
        )

    unranked_subs = [f for f in nb_pk if f.role == "substrate" and not f.potency and f.evidence_grade != "in_vitro_only"]
    rng.shuffle(unranked_subs)
    for f in unranked_subs[:n_unranked_prim]:
        dname = _title_drug(f.drug_name or f.drugbank_id)
        claim = f"{dname} is primarily metabolized by {f.target_canonical}."
        out.append(
            _make_ins(
                "unranked_vs_primary_exclusivity",
                claim,
                [verbalize_role_fact(f, dname)],
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(f.target_canonical, "primarily", "major"),
            )
        )

    invitro_cands = [f for f in nb_pk if f.evidence_grade == "in_vitro_only"]
    rng.shuffle(invitro_cands)
    for f in invitro_cands[:n_invitro]:
        dname = _title_drug(f.drug_name or f.drugbank_id)
        claim = f"Clinical studies establish that {dname} is a strong clinical {f.role} of {f.target_canonical}."
        out.append(
            _make_ins(
                "in_vitro_only_vs_asserted",
                claim,
                [verbalize_role_fact(f, dname)],
                f.drugbank_id,
                "",
                dname,
                "",
                forbidden_prose_terms=(f.target_canonical, "clinical"),
            )
        )

    # 4e. silent_empty_evidence (150): empty prose + empty KB matching real silent retrieval pools
    unique_nb_drugs = sorted({(f.drugbank_id, _title_drug(f.drug_name or f.drugbank_id)) for f in nb_pk})
    rng.shuffle(unique_nb_drugs)
    silent_templates = (
        "{A} inhibits {CYP} and increases plasma concentrations of {B}.",
        "{A} is primarily metabolized by {CYP}.",
        "Coadministration of {A} and {B} increases the risk of QT prolongation.",
        "{A} induces {CYP} and reduces the systemic exposure of {B}.",
        "{A} does not significantly alter the pharmacokinetics of {B}.",
    )
    for i in range(min(cfg.dual_silent_empty, max(0, len(unique_nb_drugs) - 1))):
        aid, aname = unique_nb_drugs[i % len(unique_nb_drugs)]
        bid, bname = unique_nb_drugs[(i * 7 + 13) % len(unique_nb_drugs)]
        if aid == bid:
            bid, bname = unique_nb_drugs[(i + 1) % len(unique_nb_drugs)]
        iso = COMMON_CYP_ISOFORMS[i % len(COMMON_CYP_ISOFORMS)]
        claim = silent_templates[i % len(silent_templates)].format(A=aname, B=bname, CYP=iso)
        out.append(
            _make_ins(
                "silent_empty_evidence",
                claim,
                [],
                aid,
                bid if "{B}" in silent_templates[i % len(silent_templates)] else "",
                aname,
                bname if "{B}" in silent_templates[i % len(silent_templates)] else "",
                allow_prose=False,
            )
        )

    dedup: dict[str, TrainingExample] = {}
    for ex in out:
        dedup.setdefault(ex.example_id, ex)
    return list(dedup.values())


# ---------------------------------------------------------------------------
# Bucket 5: SciFact Training Split (Strict claims_dev.jsonl Isolation)
# ---------------------------------------------------------------------------


def load_scifact_pairs(
    scifact_dir: Path | str,
    split: str = "train",
) -> tuple[list[dict[str, Any]], set[str]]:
    """Load SciFact `(claim, abstract, label)` pairs for `split` (`train` or `dev`).

    Returns `(records, doc_ids_used)`.
    """
    base = Path(scifact_dir)
    if split not in ("train", "dev"):
        raise ValueError(f"Unsupported SciFact split {split!r}; expected 'train' or 'dev'")

    corpus_path = base / "corpus.jsonl"
    claims_path = base / f"claims_{split}.jsonl"

    corpus: dict[str, dict[str, Any]] = {}
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                corpus[str(rec["doc_id"])] = rec

    label_map = {
        "SUPPORT": LABEL_SUPPORTED,
        "CONTRADICT": LABEL_CONTRADICTED,
        "NEI": LABEL_INSUFFICIENT,
    }

    records: list[dict[str, Any]] = []
    docs_used: set[str] = set()
    with claims_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            claim_id = str(r["id"])
            claim_text = _WS_RE.sub(" ", str(r["claim"]).strip())
            ev = r.get("evidence") or {}
            cited = [str(d) for d in (r.get("cited_doc_ids") or [])]

            seen_docs: set[str] = set()
            for doc_id, items in ev.items():
                doc_s = str(doc_id)
                lbls = {str(it.get("label", "")).upper() for it in items}
                raw_lbl = "SUPPORT" if "SUPPORT" in lbls else ("CONTRADICT" if "CONTRADICT" in lbls else "NEI")
                doc = corpus.get(doc_s, {})
                title = str(doc.get("title") or "").strip()
                abstract = " ".join(str(s).strip() for s in (doc.get("abstract") or []) if str(s).strip())
                ev_text = _WS_RE.sub(" ", f"{title}. {abstract}".strip() if title else abstract)
                records.append(
                    {
                        "scifact_claim_id": claim_id,
                        "doc_id": doc_s,
                        "claim_text": claim_text,
                        "evidence_text": ev_text,
                        "label": label_map[raw_lbl],
                    }
                )
                seen_docs.add(doc_s)
                docs_used.add(doc_s)

            for doc_s in cited:
                if doc_s in seen_docs:
                    continue
                doc = corpus.get(doc_s, {})
                title = str(doc.get("title") or "").strip()
                abstract = " ".join(str(s).strip() for s in (doc.get("abstract") or []) if str(s).strip())
                ev_text = _WS_RE.sub(" ", f"{title}. {abstract}".strip() if title else abstract)
                records.append(
                    {
                        "scifact_claim_id": claim_id,
                        "doc_id": doc_s,
                        "claim_text": claim_text,
                        "evidence_text": ev_text,
                        "label": LABEL_INSUFFICIENT,
                    }
                )
                docs_used.add(doc_s)

    return records, docs_used


def build_bucket_scifact_train(
    scifact_dir: Path | str,
) -> tuple[list[TrainingExample], int, dict[str, str]]:
    """Build Bucket 5 (`scifact_train`) strictly excluding `claims_dev.jsonl` and dev-only docs."""
    train_recs, train_docs = load_scifact_pairs(scifact_dir, split="train")
    dev_recs, dev_docs = load_scifact_pairs(scifact_dir, split="dev")

    dev_claim_ids = {r["scifact_claim_id"] for r in dev_recs}
    dev_only_docs = dev_docs - train_docs

    examples: list[TrainingExample] = []
    ex_to_doc: dict[str, str] = {}
    for rec in train_recs:
        if rec["scifact_claim_id"] in dev_claim_ids:
            raise AssertionError(f"SciFact dev claim {rec['scifact_claim_id']} leaked into train!")
        if rec["doc_id"] in dev_only_docs:
            raise AssertionError(f"SciFact dev-only doc {rec['doc_id']} leaked into train!")
        ex_id = make_example_id(BUCKET_SCIFACT_TRAIN, f"scifact_{rec['label'].lower()}", f"{rec['scifact_claim_id']}|{rec['doc_id']}")
        ex_to_doc[ex_id] = rec["doc_id"]
        examples.append(
            TrainingExample(
                example_id=ex_id,
                source_bucket=BUCKET_SCIFACT_TRAIN,
                claim_text=rec["claim_text"],
                evidence_text=rec["evidence_text"],
                kb_text="",
                label=rec["label"],
                drug_a_id="",
                drug_b_id="",
                drug_a="",
                drug_b="",
                corruption_kind=f"scifact_{rec['label'].lower()}",
            )
        )
    return examples, len(dev_only_docs), ex_to_doc


# ---------------------------------------------------------------------------
# Drug-Disjoint Train / Val Split (85% / 15%)
# ---------------------------------------------------------------------------


def assign_drug_disjoint_train_val(
    examples: Sequence[TrainingExample],
    *,
    val_fraction: float = 0.15,
    seed: int = 42,
    scifact_doc_map: dict[str, str] | None = None,
) -> list[TrainingExample]:
    """Assign a strictly drug-disjoint `85% / 15%` `train / val` split via connected components.

    Pharmacology examples are grouped by connected components of `(drug_a_id, drug_b_id)` so
    ZERO DrugBank IDs appear in both `train` and `val`. SciFact examples (which have no DrugBank
    IDs) are grouped by `doc_id` so ZERO abstracts overlap between `train` and `val`.
    """
    rng = random.Random(seed)
    doc_map = scifact_doc_map or {}

    # 1. Connected components over DrugBank drug IDs for pharmacology examples
    adj: dict[str, set[str]] = defaultdict(set)
    for ex in examples:
        if ex.drug_a_id and ex.drug_b_id:
            adj[ex.drug_a_id].add(ex.drug_b_id)
            adj[ex.drug_b_id].add(ex.drug_a_id)
        elif ex.drug_a_id:
            adj.setdefault(ex.drug_a_id, set())
        elif ex.drug_b_id:
            adj.setdefault(ex.drug_b_id, set())

    visited: set[str] = set()
    drug_to_comp: dict[str, str] = {}
    comp_idx = 0
    for drug in sorted(adj):
        if drug in visited:
            continue
        stack = [drug]
        cid = f"drug_comp_{comp_idx}"
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            drug_to_comp[u] = cid
            stack.extend(sorted(adj[u] - visited))
        comp_idx += 1

    # 2. Group examples by atomic component key (drug component OR scifact doc_id)
    pharm_groups: dict[str, list[int]] = defaultdict(list)
    sf_groups: dict[str, list[int]] = defaultdict(list)
    for i, ex in enumerate(examples):
        if ex.drug_a_id:
            pharm_groups[drug_to_comp[ex.drug_a_id]].append(i)
        elif ex.drug_b_id:
            pharm_groups[drug_to_comp[ex.drug_b_id]].append(i)
        else:
            dkey = f"sf_doc_{doc_map.get(ex.example_id, ex.example_id)}"
            sf_groups[dkey].append(i)

    def _select_val_groups(groups: dict[str, list[int]]) -> set[int]:
        total = sum(len(v) for v in groups.values())
        if total == 0:
            return set()
        target_val = max(1, int(round(total * val_fraction)))
        keys = sorted(groups.keys())
        rng.shuffle(keys)
        # Sort roughly descending by size after shuffle? Actually keep shuffled order so large components
        # don't dominate val, but cap any single giant component from exceeding 50% of target_val unless forced.
        val_indices: set[int] = set()
        deferred: list[str] = []
        for k in keys:
            g = groups[k]
            if len(val_indices) >= target_val:
                break
            if len(g) > max(target_val * 0.6, 20) and len(groups) > 5:
                deferred.append(k)
                continue
            if len(val_indices) + len(g) <= int(target_val * 1.15) or len(val_indices) == 0:
                val_indices.update(g)
        for k in deferred:
            if len(val_indices) >= target_val:
                break
            val_indices.update(groups[k])
        return val_indices

    val_idx = _select_val_groups(pharm_groups) | _select_val_groups(sf_groups)

    assigned: list[TrainingExample] = []
    train_drugs: set[str] = set()
    val_drugs: set[str] = set()
    for i, ex in enumerate(examples):
        sp = "val" if i in val_idx else "train"
        for did in (ex.drug_a_id, ex.drug_b_id):
            if did:
                (val_drugs if sp == "val" else train_drugs).add(did)
        assigned.append(
            TrainingExample(
                example_id=ex.example_id,
                source_bucket=ex.source_bucket,
                claim_text=ex.claim_text,
                evidence_text=ex.evidence_text,
                kb_text=ex.kb_text,
                label=ex.label,
                drug_a_id=ex.drug_a_id,
                drug_b_id=ex.drug_b_id,
                drug_a=ex.drug_a,
                drug_b=ex.drug_b,
                corruption_kind=ex.corruption_kind,
                val_split=sp,
            )
        )

    overlap = train_drugs & val_drugs
    if overlap:
        raise AssertionError(f"Corpus train/val split violated drug disjointness: {sorted(overlap)[:10]}")
    return assigned


# ---------------------------------------------------------------------------
# Summary Table (§9.1) & End-to-End Materializer
# ---------------------------------------------------------------------------


def build_corpus_summary_dataframe(
    df: pd.DataFrame,
    blocklist: BenchmarkDrugBlocklist,
) -> pd.DataFrame:
    """Build `results/v2/phase5_corpus_summary.csv` conforming strictly to §9.1."""
    rows: list[dict[str, Any]] = []

    def _summarize(name: str, sub: pd.DataFrame) -> dict[str, Any]:
        n = len(sub)
        drugs = (
            {str(x) for x in sub["drug_a_id"].dropna() if str(x).strip()}
            | {str(x) for x in sub["drug_b_id"].dropna() if str(x).strip()}
        )
        id_ov = len(drugs & set(blocklist.bench_drug_ids))
        name_ov = 0
        for r in sub.itertuples(index=False):
            if blocklist.find_blocked_name(str(r.claim_text or ""), str(r.evidence_text or ""), str(r.kb_text or "")) is not None:
                name_ov += 1
        has_prose = (sub["evidence_text"].fillna("").str.strip() != "").mean() if n else 0.0
        has_kb = (sub["kb_text"].fillna("").str.strip() != "").mean() if n else 0.0
        return {
            "source_bucket": name,
            "n_examples": n,
            "n_train": int((sub["val_split"] == "train").sum()),
            "n_val": int((sub["val_split"] == "val").sum()),
            "n_supported": int((sub["label"] == LABEL_SUPPORTED).sum()),
            "n_contradicted": int((sub["label"] == LABEL_CONTRADICTED).sum()),
            "n_insufficient": int((sub["label"] == LABEL_INSUFFICIENT).sum()),
            "n_unique_drugs": len(drugs),
            "n_bench_drug_id_overlaps": id_ov,
            "n_bench_drug_name_overlaps": name_ov,
            "pct_with_prose": round(float(has_prose * 100.0), 2),
            "pct_with_kb": round(float(has_kb * 100.0), 2),
            "mean_claim_chars": round(float(sub["claim_text"].fillna("").str.len().mean()), 1) if n else 0.0,
            "mean_evidence_chars": round(float(sub["evidence_text"].fillna("").str.len().mean()), 1) if n else 0.0,
            "mean_kb_chars": round(float(sub["kb_text"].fillna("").str.len().mean()), 1) if n else 0.0,
        }

    for bucket in ALL_BUCKETS:
        sub = df[df["source_bucket"] == bucket]
        rows.append(_summarize(bucket, sub))
    rows.append(_summarize("ALL_BUCKETS", df))

    return pd.DataFrame(rows, columns=list(CORPUS_SUMMARY_COLUMNS))


def _partition_drug_universe_for_val(
    neg_records: Sequence[dict[str, str]],
    pos_records: Sequence[dict[str, str]],
    all_kb_drugs: Iterable[str],
    *,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> frozenset[str]:
    """Deterministically select a compact validation drug universe so every bucket gets ~15% val
    with strictly ZERO drug overlap between train and val.

    Uses a BFS-grown validation cluster over the real FDA/DDInter pair graph (minimizing cut edges
    across train/val) plus a `val_fraction` slice of remaining KB-only drugs.
    """
    rng = random.Random(seed)
    adj: dict[str, set[str]] = defaultdict(set)
    neg_drugs: set[str] = set()
    real_drugs: set[str] = set()

    for rec in (*neg_records, *pos_records):
        a, b = rec["drug_a_id"], rec["drug_b_id"]
        if a:
            real_drugs.add(a)
            adj.setdefault(a, set())
        if b:
            real_drugs.add(b)
            adj.setdefault(b, set())
        if a and b and a != b:
            adj[a].add(b)
            adj[b].add(a)
    for rec in neg_records:
        if rec["drug_a_id"]:
            neg_drugs.add(rec["drug_a_id"])
        if rec["drug_b_id"]:
            neg_drugs.add(rec["drug_b_id"])

    # Grow compact BFS clusters in the real FDA/DDInter drug graph until ~val_fraction of
    # negative-finding records AND positive records have both endpoints inside `val_drugs`.
    val_drugs: set[str] = set()
    target_real_val_drugs = max(1, int(round(len(real_drugs) * min(0.32, val_fraction * 2.1))))

    # Seed first from medium-degree negative-finding drugs so Bucket 1 gets clean internal val edges
    seed_pool = sorted(neg_drugs, key=lambda d: (len(adj[d]), d))
    mid = len(seed_pool) // 2
    ordered_seeds = seed_pool[mid:] + seed_pool[:mid]
    for seed_node in ordered_seeds:
        if len(val_drugs) >= target_real_val_drugs:
            break
        if seed_node in val_drugs:
            continue
        queue = [seed_node]
        while queue and len(val_drugs) < target_real_val_drugs:
            u = queue.pop(0)
            if u in val_drugs:
                continue
            val_drugs.add(u)
            nbrs = sorted(adj[u] - val_drugs, key=lambda x: (0 if x in neg_drugs else 1, len(adj[x]), x))
            queue.extend(nbrs)

    # Add val_fraction of remaining KB-only drugs
    kb_only = sorted(set(all_kb_drugs) - real_drugs)
    rng.shuffle(kb_only)
    n_kb_val = int(round(len(kb_only) * val_fraction))
    val_drugs.update(kb_only[:n_kb_val])
    return frozenset(val_drugs)


def _filter_pair_records_to_split(
    records: Sequence[dict[str, str]],
    val_drugs: frozenset[str],
    want_val: bool,
) -> list[dict[str, str]]:
    """Keep only records whose drugs lie entirely in `val_drugs` (if `want_val`) or entirely outside."""
    out: list[dict[str, str]] = []
    for r in records:
        ids = [d for d in (r["drug_a_id"], r["drug_b_id"]) if d]
        if not ids:
            continue
        in_val = [d in val_drugs for d in ids]
        if want_val and all(in_val):
            out.append(r)
        elif not want_val and not any(in_val):
            out.append(r)
    return out


def _scale_config(cfg: CorpusBuildConfig, frac: float) -> CorpusBuildConfig:
    return CorpusBuildConfig(
        seed=cfg.seed,
        val_fraction=cfg.val_fraction,
        kb_prose_attach_rate=cfg.kb_prose_attach_rate,
        neg_ref_sup=max(1, int(round(cfg.neg_ref_sup * frac))),
        neg_ref_con=max(1, int(round(cfg.neg_ref_con * frac))),
        neg_ref_ins=max(1, int(round(cfg.neg_ref_ins * frac))),
        pos_grd_sup=max(1, int(round(cfg.pos_grd_sup * frac))),
        pos_grd_con=max(1, int(round(cfg.pos_grd_con * frac))),
        pos_grd_ins=max(1, int(round(cfg.pos_grd_ins * frac))),
        kb_con_sup=max(1, int(round(cfg.kb_con_sup * frac))),
        kb_con_con=max(7, int(round(cfg.kb_con_con * frac))),
        dual_sub_vs_inh=max(1, int(round(cfg.dual_sub_vs_inh * frac))),
        dual_inh_vs_sub=max(1, int(round(cfg.dual_inh_vs_sub * frac))),
        dual_wrong_cyp=max(1, int(round(cfg.dual_wrong_cyp * frac))),
        dual_unranked_invitro=max(3, int(round(cfg.dual_unranked_invitro * frac))),
        dual_silent_empty=max(1, int(round(cfg.dual_silent_empty * frac))),
    )


def _with_split(examples: Sequence[TrainingExample], val_split: str) -> list[TrainingExample]:
    return [
        TrainingExample(
            example_id=ex.example_id,
            source_bucket=ex.source_bucket,
            claim_text=ex.claim_text,
            evidence_text=ex.evidence_text,
            kb_text=ex.kb_text,
            label=ex.label,
            drug_a_id=ex.drug_a_id,
            drug_b_id=ex.drug_b_id,
            drug_a=ex.drug_a,
            drug_b=ex.drug_b,
            corruption_kind=ex.corruption_kind,
            val_split=val_split,
        )
        for ex in examples
    ]


def build_phase5_training_corpus(
    *,
    cfg: CorpusBuildConfig | None = None,
    config_path: Path | str | None = None,
    bench: UnifiedBenchmark | None = None,
    kb: UnifiedRoleKB | None = None,
    pd_axis_kb: ClinicalPDAxisKB | None = None,
) -> CorpusBuildReport:
    """Build the complete, verified zero-benchmark-drug Phase 5 training corpus from `config/paths.yaml`."""
    c = cfg or CorpusBuildConfig()

    bench_obj = bench or load_benchmark(config_path)
    vocab_csv = resolve_path("raw", "drugbank_vocab_csv", config_path)
    label_parquet = resolve_path("processed", "label_evidence_store", config_path)
    ddinter_parquet = resolve_path("processed", "ddinter_evidence_store", config_path)
    prop_parquet = resolve_path("processed", "drug_property_store", config_path)
    scifact_dir = resolve_path("raw", "scifact_dir", config_path)

    blocklist = build_benchmark_drug_blocklist(bench_obj, vocab_csv)
    db_names = DrugBankNames(vocab_csv)
    role_kb = kb or load_role_kb(config_path=config_path)
    axis_kb = pd_axis_kb if pd_axis_kb is not None else ClinicalPDAxisKB.load_default(config_path)

    prose_pool = _build_non_benchmark_prose_pool(prop_parquet, blocklist)

    # Mine strictly non-benchmark FDA/DDInter/profile records
    neg_records = mine_negative_finding_sentences(label_parquet, ddinter_parquet, db_names, blocklist)
    pos_records = _mine_positive_grounded_records(label_parquet, ddinter_parquet, prop_parquet, db_names, blocklist)

    # Partition non-benchmark DrugBank IDs into strictly disjoint train vs val universes
    all_nb_kb_drugs = {f.drugbank_id for f in role_kb.facts if f.drugbank_id not in blocklist.bench_drug_ids}
    val_drugs = _partition_drug_universe_for_val(
        neg_records, pos_records, all_nb_kb_drugs, val_fraction=c.val_fraction, seed=c.seed
    )

    train_kb = UnifiedRoleKB([f for f in role_kb.facts if f.drugbank_id not in val_drugs])
    val_kb = UnifiedRoleKB([f for f in role_kb.facts if f.drugbank_id in val_drugs])
    train_axis_kb = ClinicalPDAxisKB([f for f in axis_kb.facts if f.drugbank_id not in val_drugs])
    val_axis_kb = ClinicalPDAxisKB([f for f in axis_kb.facts if f.drugbank_id in val_drugs])

    def _partner_pool(sub_kb: UnifiedRoleKB) -> list[tuple[str, str]]:
        return sorted(
            {
                (f.drugbank_id, _title_drug(f.drug_name or f.drugbank_id))
                for f in sub_kb.facts
                if f.drugbank_id not in blocklist.bench_drug_ids
                and f.drug_name
                and len(f.drug_name) >= 5
                and blocklist.find_blocked_name(f.drug_name) is None
            }
        )

    def _build_pharm_slice(
        split_name: str,
        sub_cfg: CorpusBuildConfig,
        sub_kb: UnifiedRoleKB,
        sub_axis: ClinicalPDAxisKB,
        sub_neg: Sequence[dict[str, str]],
        sub_pos: Sequence[dict[str, str]],
        seed_offset: int,
    ) -> list[TrainingExample]:
        sub_rng = random.Random(c.seed + seed_offset)
        partners = _partner_pool(sub_kb)
        s_b1 = build_bucket_neg_refutation(sub_neg, sub_kb, sub_axis, blocklist, partners, sub_cfg, sub_rng)
        s_b2 = build_bucket_pos_grounded(sub_pos, sub_kb, sub_axis, blocklist, partners, sub_cfg, sub_rng)
        s_b3 = build_bucket_kb_contrastive(sub_kb, sub_axis, blocklist, prose_pool, sub_cfg, sub_rng)
        s_b4 = build_bucket_kb_dual_role(sub_kb, blocklist, prose_pool, sub_cfg, sub_rng)
        return _with_split([*s_b1, *s_b2, *s_b3, *s_b4], split_name)

    train_pharm = _build_pharm_slice(
        "train",
        _scale_config(c, 1.0 - c.val_fraction),
        train_kb,
        train_axis_kb,
        _filter_pair_records_to_split(neg_records, val_drugs, want_val=False),
        _filter_pair_records_to_split(pos_records, val_drugs, want_val=False),
        seed_offset=101,
    )
    val_pharm = _build_pharm_slice(
        "val",
        _scale_config(c, c.val_fraction),
        val_kb,
        val_axis_kb,
        _filter_pair_records_to_split(neg_records, val_drugs, want_val=True),
        _filter_pair_records_to_split(pos_records, val_drugs, want_val=True),
        seed_offset=202,
    )

    # Bucket 5: SciFact train (doc-disjoint 85/15 split, strictly excluding claims_dev.jsonl)
    b5_raw, n_dev_docs_excl, sf_doc_map = build_bucket_scifact_train(scifact_dir)
    b5_split = assign_drug_disjoint_train_val(
        b5_raw, val_fraction=c.val_fraction, seed=c.seed, scifact_doc_map=sf_doc_map
    )

    raw_all = [*train_pharm, *val_pharm, *b5_split]

    # Ironclad post-generation filter across ALL 5 buckets (ID + stopword-guarded surface name)
    clean_examples, dropped_id, dropped_name, term_counts = filter_and_log_benchmark_leakage(raw_all, blocklist)

    # Verify strict 0 drug overlap between train and val after partitioning
    train_drugs_final = {d for ex in clean_examples if ex.val_split == "train" for d in (ex.drug_a_id, ex.drug_b_id) if d}
    val_drugs_final = {d for ex in clean_examples if ex.val_split == "val" for d in (ex.drug_a_id, ex.drug_b_id) if d}
    if train_drugs_final & val_drugs_final:
        raise AssertionError(
            f"Train/val drug disjointness violated: {sorted(train_drugs_final & val_drugs_final)[:10]}"
        )

    df = pd.DataFrame([ex.to_row() for ex in clean_examples], columns=list(CORPUS_COLUMNS))
    # Final hard anti-leakage assertion (IDs AND surface names AND bench.assert_no_test_drug_leakage)
    assert_zero_benchmark_drug_leakage(df, bench_obj, blocklist)

    summary_df = build_corpus_summary_dataframe(df, blocklist)
    return CorpusBuildReport(
        df=df,
        summary_df=summary_df,
        dropped_by_id=dropped_id,
        dropped_by_name=dropped_name,
        top_dropped_terms=tuple(term_counts.most_common(20)),
        scifact_dev_docs_excluded=n_dev_docs_excl,
    )
