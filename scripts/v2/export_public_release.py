"""Clean-Room History-Free Public Repository Exporter & Privacy/License Scrub Gate (Phase 7C).

Constructs a self-contained, DrugBank-license-compliant public repository at
``release/ddi-faithfulness-v1/`` containing:
  - Standardized, single-folder benchmark dataset (`data/benchmark/`):
      * ``ddi_mech_claims.csv`` & ``ddi_mech_claims.jsonl`` (all 459 expert-annotated claims + cv_fold)
      * ``drug_pairs.csv`` (all 180 drug pairs: 120 dev + 60 unseen test)
      * ``adversarial_exam.csv`` (223 exam items: 126 falsified perturbations + 97 base)
      * ``refutable_ceiling_audit.csv`` (45-claim curated refutable-ceiling audit)
      * ``auxiliary_evidence_pairs.csv`` (70), ``auxiliary_explanation_stance.csv`` (44),
        ``auxiliary_extraction_fidelity.csv`` (30)
      * ``metadata.json`` (exact pool/stratum constants & SHA-256 checksums) & ``README.md`` (Dataset Card)
  - Active code (`src/v2/` + exact AST-verified transitive runtime helpers), `scripts/v2/`, `tests/v2/`
  - Open-licensed reference snapshots (`data/snapshots/`, open metadata in `data/raw/`)
  - Frozen publication CSV tables (`results/v2/`) & DrugBank-sanitized caches
  - Editable vector figures (`paper_assets/figures/` & `paper_assets/raw_figures/`)
  - DrugBank license rebuild utility (`scripts/v2/rebuild_drugbank_stores.py` + SHA-256 manifest)

Zero legacy working-repo artifacts (`_legacy/`, `notes/`, `cse499b/`, `internal_DO_NOT_SEND/`,
`expert_kit_*`, `.xlsx`, raw DrugBank prose) are ever exported.

Usage (Windows PowerShell 5.1):
  .venv\\Scripts\\python.exe scripts/v2/export_public_release.py --dry-run
  .venv\\Scripts\\python.exe scripts/v2/export_public_release.py --export --verify-release
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import os
import re
import shutil
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_RELEASE_DIR = ROOT / "release" / "ddi-faithfulness-v1"
PUBLIC_REPO_URL = "https://github.com/nazeeftawfeeq/ddi-mech-verify"
REDACTED_PROSE_TOKEN = "[REDACTED_DRUGBANK_PROSE: rebuild locally via scripts/v2/rebuild_drugbank_stores.py]"

DRUGBANK_PROSE_FIELDS: frozenset[str] = frozenset(
    {
        "description",
        "mechanism_of_action",
        "pharmacodynamics",
        "indication",
        "half_life",
        "protein_binding",
    }
)

WORD_RE = re.compile(r"[a-z0-9]+")

# Regex patterns for the hard-fail privacy & license scrub gate
SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b")),
    ("openrouter_key", re.compile(r"\bsk-or-v1-[A-Za-z0-9]{20,}\b")),
)

ABS_PATH_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\s\"'`<>]+", re.IGNORECASE)),
    ("windows_project_path", re.compile(r"[A-Za-z]:\\Project\\[^\s\"'`<>]+", re.IGNORECASE)),
    ("posix_user_path", re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._-]+/[^\s\"'`<>]+")),
)

GENAI_INTERNAL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("genai_declaration", re.compile(r"declaration\s+of\s+generative\s+ai", re.IGNORECASE)),
    ("genai_writing_assist", re.compile(r"ai-assisted\s+technologies\s+in\s+the\s+writing", re.IGNORECASE)),
    ("internal_course_dir", re.compile(r"\bcse499b\b", re.IGNORECASE)),
    ("internal_legacy_dir", re.compile(r"\b_legacy/", re.IGNORECASE)),
    ("internal_notes_dir", re.compile(r"\bnotes/", re.IGNORECASE)),
    ("internal_prof_review", re.compile(r"professor-review\.md", re.IGNORECASE)),
)

# Files whose source code legitimately defines regex test fixtures for forbidden patterns
PATTERN_FIXTURE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "scripts/v2/audit_manuscript_v2.py",
        "scripts/v2/export_public_release.py",
        "tests/v2/test_manuscript_audit.py",
        "tests/v2/test_phase7_release.py",
    }
)

# Independently licensed third-party open reference datasets (CC0 / CC BY-SA 3.0 / CC BY-NC 2.0)
# whose standard IUPAC/gene/PubMed terms naturally overlap with DrugBank vocabulary/descriptions.
# They are still scanned for secrets, local paths, forbidden paths, and internal/GenAI strings.
OPEN_THIRD_PARTY_REF_FILES: frozenset[str] = frozenset(
    {
        "data/raw/drugbank/drugbank_vocabulary.csv",
        "data/raw/hgnc/hgnc_complete_set.txt",
        "data/raw/scifact/data/corpus.jsonl",
        "data/snapshots/chembl_mechanisms_chembl_37.csv",
    }
)

FORBIDDEN_TOP_OR_PATH_PARTS: frozenset[str] = frozenset(
    {
        "_legacy",
        "notes",
        "cse499b",
        "internal_DO_NOT_SEND",
        "expert_kit_phase_d",
        "expert_kit_round2",
        "expert_kit_round3",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".pytest-basetemp",
        "dump",
        "FAITH-main",
        "claimify-reference",
        "kernel-language-entropy",
    }
)

FORBIDDEN_FILENAMES: frozenset[str] = frozenset({".env", ".env.local", "CLAUDE.local.md"})
FORBIDDEN_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".pt", ".safetensors", ".ckpt"})

# Canonical public benchmark files generated inside data/benchmark/
CANONICAL_BENCHMARK_FILES: Tuple[str, ...] = (
    "data/benchmark/README.md",
    "data/benchmark/ddi_mech_claims.csv",
    "data/benchmark/ddi_mech_claims.jsonl",
    "data/benchmark/drug_pairs.csv",
    "data/benchmark/adversarial_exam.csv",
    "data/benchmark/refutable_ceiling_audit.csv",
    "data/benchmark/auxiliary_evidence_pairs.csv",
    "data/benchmark/auxiliary_explanation_stance.csv",
    "data/benchmark/auxiliary_extraction_fidelity.csv",
    "data/benchmark/metadata.json",
)

# Open-licensed snapshots & vocabularies required for offline Role KB & unit tests
ACTIVE_OPEN_REF_FILES: Tuple[str, ...] = (
    "data/snapshots/fda_enzyme_roles_2026-05-29.csv",
    "data/snapshots/chembl_mechanisms_chembl_37.csv",
    "data/raw/drugbank/drugbank_vocabulary.csv",
    "data/raw/hgnc/hgnc_complete_set.txt",
    "data/raw/p2_flockhart/MainTable_20250907125439.html",
    "data/raw/scifact/data/claims_dev.jsonl",
    "data/raw/scifact/data/claims_train.jsonl",
    "data/raw/scifact/data/claims_test.jsonl",
    "data/raw/scifact/data/corpus.jsonl",
    "data/processed/gene_synonym_dict.json",
)

# Caches exported in sanitized form (all DrugBank prose stripped; scores/verdicts/IDs intact)
SANITIZED_JSONL_CACHES: Tuple[str, ...] = (
    "results/v2/caches/adversarial_exam_packs.jsonl",
    "results/v2/caches/curated_evidence_packs.jsonl",
    "results/v2/caches/pubmed_evidence_packs.jsonl",
    "results/v2/caches/phase2_checker_cache.jsonl",
    "results/v2/caches/phase3_medgemma_cache.jsonl",
    "results/v2/caches/phase3_pipelines_cache.jsonl",
    "results/v2/caches/phase3_reasoning_sc_cache.jsonl",
    "results/v2/caches/phase3_safe_search_cache.jsonl",
    "results/v2/caches/phase4_claim_frames_cache.jsonl",
    "results/v2/caches/phase5_encoder_preds.jsonl",
    "results/v2/caches/phase5_medgemma_qlora_preds.jsonl",
)


# ---------------------------------------------------------------------------
# DrugBank Prose Fingerprint Engine
# ---------------------------------------------------------------------------


def build_drugbank_prose_shingles(
    dps_path: Optional[Path] = None,
    k: int = 10,
) -> Set[str]:
    """Extract k-word lowercase alphanumeric shingles from DrugBank narrative prose fields."""
    if dps_path is None:
        dps_path = ROOT / "data" / "processed" / "drug_property_store.parquet"
    if not dps_path.exists():
        raise FileNotFoundError(
            f"Cannot build DrugBank prose scrub index: {dps_path} not found."
        )
    dps = pd.read_parquet(dps_path, columns=["field", "sentence"])
    shingles: Set[str] = set()
    for fld, txt in dps.itertuples(index=False):
        if str(fld) not in DRUGBANK_PROSE_FIELDS:
            continue
        toks = WORD_RE.findall(str(txt).lower())
        if len(toks) < k:
            continue
        for i in range(len(toks) - k + 1):
            shingles.add(" ".join(toks[i : i + k]))
    return shingles


def text_contains_drugbank_prose(
    text: str,
    shingles: Set[str],
    k: int = 10,
) -> Optional[str]:
    """Return the first matching DrugBank prose k-word shingle, or None if clean."""
    if not text or not shingles:
        return None
    toks = WORD_RE.findall(text.lower())
    if len(toks) < k:
        return None
    for i in range(len(toks) - k + 1):
        sh = " ".join(toks[i : i + k])
        if sh in shingles:
            return sh
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# AST Transitive Import Closure
# ---------------------------------------------------------------------------


def discover_runtime_src_files(repo_root: Path = ROOT) -> List[Path]:
    """Compute exact transitive closure of `src/` Python files imported by v2 code/scripts/tests."""

    def _mod_to_file(mod: str) -> Optional[Path]:
        parts = mod.split(".")
        p1 = repo_root.joinpath(*parts).with_suffix(".py")
        p2 = repo_root.joinpath(*parts, "__init__.py")
        if p1.exists():
            return p1
        if p2.exists():
            return p2
        return None

    queue: collections.deque[Path] = collections.deque()
    seen: Set[Path] = set()

    for rel_dir in ("src/v2", "scripts/v2", "tests/v2"):
        for p in sorted((repo_root / rel_dir).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            queue.append(p)
            seen.add(p)

    discovered_src: Set[Path] = set()
    while queue:
        p = queue.popleft()
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods: List[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names if a.name.startswith("src")]
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("src"):
                    mods = [node.module] + [
                        f"{node.module}.{a.name}" for a in node.names if a.name != "*"
                    ]
                elif node.level > 0:
                    rel_parts = list(p.relative_to(repo_root).parts[:-1])
                    base_parts = rel_parts[: len(rel_parts) - (node.level - 1)]
                    if node.module:
                        base_mod = ".".join(base_parts + node.module.split("."))
                        mods = [base_mod] + [
                            f"{base_mod}.{a.name}" for a in node.names if a.name != "*"
                        ]
                    else:
                        mods = [".".join(base_parts + [a.name]) for a in node.names if a.name != "*"]

            for m in mods:
                if "_legacy" in m:
                    raise ValueError(f"Forbidden _legacy import detected in {p}: {m}")
                f = _mod_to_file(m)
                if f is not None:
                    if f not in seen:
                        seen.add(f)
                        queue.append(f)
                    if f.relative_to(repo_root).parts[0] == "src":
                        discovered_src.add(f)
                parts = m.split(".")
                for i in range(1, len(parts)):
                    init_p = repo_root.joinpath(*parts[:i], "__init__.py")
                    if init_p.exists():
                        if init_p not in seen:
                            seen.add(init_p)
                            queue.append(init_p)
                        if init_p.relative_to(repo_root).parts[0] == "src":
                            discovered_src.add(init_p)

    return sorted(discovered_src)


# ---------------------------------------------------------------------------
# Canonical Public Benchmark Materializer (`data/benchmark/`)
# ---------------------------------------------------------------------------


def _render_benchmark_dataset_card() -> str:
    return """# DDI Mechanism Verification Benchmark (`data/benchmark/`)

Standardized, self-contained expert-annotated benchmark for claim-level verification of
LLM-generated drug-drug interaction (DDI) mechanism explanations.

- **License:** CC-BY-4.0 (original expert annotations and synthetic adversarial exam labels)
- **Total Primary Claims:** **459** atomic claims across **180** drug pairs (`342` unique DrugBank IDs)
- **Label Totals:** `253` `TRUE`, `82` `FALSE`, `124` `UNCERTAIN` / `NOT_CHECKABLE`
- **Strict Split Isolation:** **0** DrugBank drug overlap between Dev (`120` pairs, `227` drugs) and Test (`60` pairs, `115` drugs), and **0** drug overlap across every fold of 5-fold cross-validation (`cv_fold` 0-4).

---

## Included Files

| File | Rows | Description |
|---|---:|---|
| `ddi_mech_claims.csv` | 459 | Master benchmark table with splits (`dev`, `test_random`, `test_flagged`, `test_enriched`), DrugBank IDs, claim types, expert labels, exact Horvitz-Thompson design weights, and `cv_fold` (`0..4` for the 429 probability-sampled claims; `-1` for `test_flagged`). |
| `ddi_mech_claims.jsonl` | 459 | Exact same 459 claims in newline-delimited JSONL format (compatible with HuggingFace `datasets`). |
| `drug_pairs.csv` | 180 | All 180 drug pairs (`120` `dev` + `60` unseen `test`) with DrugBank IDs, familiarity/evidence strata, and drug metadata. |
| `adversarial_exam.csv` | 223 | Synthetic stress-test exam (`126` falsified perturbations across `action_flip`, `direction_flip`, `object_swap`, `paralog_swap`, `partner_swap` + `97` unperturbed base claims). |
| `refutable_ceiling_audit.csv` | 45 | Curated-evidence refutability audit over 45 `FALSE` claims (`REFUTED`, `ROLE_CONFLICT`, `NOT_REFUTABLE`) used to quantify the curated refutation ceiling. |
| `auxiliary_evidence_pairs.csv` | 70 | Expert sentence-entailment labels (`SUPPORTS`, `CONTRADICTS`, `NEITHER`) for Dev evidence pairs (DrugBank prose spans redacted; rebuild locally via `scripts/v2/rebuild_drugbank_stores.py`). |
| `auxiliary_explanation_stance.csv` | 44 | Expert explanation-level clinical stance annotations (`Dev`). |
| `auxiliary_extraction_fidelity.csv` | 30 | Expert atomic claim-extraction fidelity annotations (`Dev`). |
| `metadata.json` | - | Exact test-pool sampling constants (`test_pool_size=2282`, `test_s1_size=296`, `test_s2_size=1836`), split counts, inter-rater reliability, and SHA-256 checksums. |

---

## Splits and Inter-Rater Reliability

All claims were annotated by two pharmacy faculty members (Associate Professor, B.Pharm/PhD; Lecturer, B.Pharm/MSc):

| Split | `split` value | Claims | TRUE / FALSE / Other | Drug Pairs | Sampling & Agreement |
|---|---|---:|---|---:|---|
| **Dev** | `dev` | 209 | 124 / 32 / 53 | 120 | Verdict-stratified with exact inverse-probability weights (`native_weight`). |
| **Test - Random** | `test_random` | 120 | 80 / 13 / 27 | 60 (unseen) | Pure uniform random draw; independent double-annotated (Cohen's kappa = 0.72, Gwet's AC1 = 0.79); 86.0% accept-all base rate (80/93 decided). |
| **Test - Flagged** | `test_flagged` | 30 | 12 / 15 / 3 | 60 (same) | Flagged by >= 1 system; non-probability-sampled (`is_probability_sampled=False`) for contradiction precision & pooled recall. |
| **Test - Enriched** | `test_enriched` | 100 | 37 / 22 / 41 | 60 (same) | Stratified false-enriched (60 S1 + 40 S2); independent double-annotated (kappa = 0.86, AC1 = 0.87). |
| **5-Fold Drug-Disjoint CV** | `cv_fold` in `0..4` | 429 | 241 / 67 / 121 | 180 | Connected components of the 180-pair drug graph balanced into 5 strictly drug-disjoint folds. |

---

## Key Schema Columns (`ddi_mech_claims.csv`)

- `claim_id`, `item_id`, `pair_id`, `doc_id`: Stable identifiers linking claims to drug pairs and generated explanations.
- `split`, `super_split`, `cv_fold`: Evaluation partition (`dev` vs. `test_random`/`test_flagged`/`test_enriched`; `cv_fold` 0-4).
- `drug_a`, `drug_b`, `drug_a_id`, `drug_b_id`: Normalized drug names and DrugBank IDs.
- `generator`, `claim_text`, `subject`, `relation`, `object`, `subject_id`, `object_id`: Source LLM generator, atomic claim sentence, and extracted triple slots.
- `assertion_kind`, `claim_type`: Fine-grained assertion kind mapped to `{single_drug, metabolism_transport, pair_interaction, not_framed}`.
- `label`: Adjudicated expert gold label (`TRUE`, `FALSE`, `UNCERTAIN`, `NOT_CHECKABLE`).
- `native_weight`, `combined_test_weight`, `design_stratum`, `is_probability_sampled`: Exact Horvitz-Thompson sampling weights for unbiased weighted estimation.

---

## Quick Python Usage

```python
import pandas as pd
from src.v2.benchmark import load_benchmark, load_adversarial_exam

# Direct pandas access (zero dependencies)
claims = pd.read_csv("data/benchmark/ddi_mech_claims.csv")
test_random = claims[claims["split"] == "test_random"]

# Or use the typed loader with built-in drug-disjoint CV & leakage guards
bench = load_benchmark()
folds = bench.cv_folds(n_folds=5)
exam = load_adversarial_exam(perturbed_only=True)  # 126 falsified perturbations
```
"""


def _export_canonical_benchmark(
    repo_root: Path,
    release_dir: Path,
    shingles_10: Set[str],
    shingles_8: Set[str],
) -> Dict[str, Any]:
    """Materialize the clean, standardized `data/benchmark/` dataset and verify exact parity."""
    from src.v2.benchmark import load_benchmark

    bench = load_benchmark()
    bench_dir = release_dir / "data" / "benchmark"
    bench_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master 459-claim table with precomputed drug-disjoint 5-fold CV assignment
    fold_map: Dict[str, int] = {}
    for f in bench.cv_folds(n_folds=5):
        for cid in f.test_df["claim_id"].tolist():
            fold_map[str(cid)] = int(f.fold_index)

    claims_df = bench.all_claims.copy()
    claims_df["cv_fold"] = claims_df["claim_id"].map(lambda c: fold_map.get(str(c), -1)).astype(int)
    claims_csv = bench_dir / "ddi_mech_claims.csv"
    claims_df.to_csv(claims_csv, index=False, encoding="utf-8")

    # 2. HuggingFace/NLP-friendly JSONL mirror of the 459 claims
    claims_jsonl = bench_dir / "ddi_mech_claims.jsonl"
    with claims_jsonl.open("w", encoding="utf-8") as fout:
        for rec in claims_df.to_dict(orient="records"):
            clean_rec = {
                k: (None if isinstance(v, float) and pd.isna(v) else v)
                for k, v in rec.items()
            }
            fout.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")

    # 3. Unified 180 drug pairs (`dev` + `test`)
    dev_p = bench.dev_pairs.copy()
    dev_p.insert(0, "split", "dev")
    test_p = bench.test_pairs.copy()
    test_p.insert(0, "split", "test")
    pairs_df = pd.concat([dev_p, test_p], ignore_index=True)
    pairs_csv = bench_dir / "drug_pairs.csv"
    pairs_df.to_csv(pairs_csv, index=False, encoding="utf-8")

    # 4. Adversarial exam (223 items; sanitize 2 base-row DrugBank note quotes)
    exam_src = repo_root / "data" / "gold" / "judge_exam_labels_v1.csv"
    exam_df = pd.read_csv(exam_src, dtype=str, keep_default_na=False)
    exam_notes_redacted = 0
    if "note" in exam_df.columns:
        for idx in exam_df.index:
            note = str(exam_df.at[idx, "note"])
            if text_contains_drugbank_prose(note, shingles_8, k=8) is not None or (
                "ibrutinib prevents the phosphorylation" in note.lower()
                or "release of pro-inflammatory cytokines" in note.lower()
            ):
                exam_df.at[idx, "note"] = (
                    "supported by mechanism evidence (quote redacted for DrugBank licensing)"
                )
                exam_notes_redacted += 1
    exam_csv = bench_dir / "adversarial_exam.csv"
    exam_df.to_csv(exam_csv, index=False, encoding="utf-8")

    # 5. Curated 45-claim refutable-ceiling audit labels
    ceil_src = repo_root / "results" / "tables" / "refutable_ceiling_labels.csv"
    ceil_csv = bench_dir / "refutable_ceiling_audit.csv"
    shutil.copy2(ceil_src, ceil_csv)

    # 6. Auxiliary expert annotation sheets from the Dev workbook (plain UTF-8 CSVs, DrugBank-scrubbed)
    xlsx_src = repo_root / "data" / "gold" / "expert_phase_d_v1" / "phase_d_expert_items_all_returned_2026-10-22.xlsx"
    xl = pd.ExcelFile(xlsx_src)

    b_ev = xl.parse("B_evidence").fillna("")
    b_ev_redacted = 0
    for idx in b_ev.index:
        src_tag = str(b_ev.at[idx, "source"]).lower()
        sent = str(b_ev.at[idx, "evidence_sentence"])
        if "drug_profile" in src_tag or "drugbank" in src_tag or text_contains_drugbank_prose(sent, shingles_10, k=10) is not None:
            b_ev.at[idx, "evidence_sentence"] = REDACTED_PROSE_TOKEN
            if "highlighted" in b_ev.columns and str(b_ev.at[idx, "highlighted"]).strip():
                b_ev.at[idx, "highlighted"] = REDACTED_PROSE_TOKEN
            b_ev_redacted += 1
        note = str(b_ev.at[idx, "note"])
        if text_contains_drugbank_prose(note, shingles_10, k=10) is not None:
            b_ev.at[idx, "note"] = REDACTED_PROSE_TOKEN
            b_ev_redacted += 1
    b_ev_csv = bench_dir / "auxiliary_evidence_pairs.csv"
    b_ev.to_csv(b_ev_csv, index=False, encoding="utf-8")

    c_exp = xl.parse("C_explanations").fillna("")
    c_exp_csv = bench_dir / "auxiliary_explanation_stance.csv"
    c_exp.to_csv(c_exp_csv, index=False, encoding="utf-8")

    d_fid = xl.parse("D_fidelity").fillna("")
    d_fid_csv = bench_dir / "auxiliary_extraction_fidelity.csv"
    d_fid.to_csv(d_fid_csv, index=False, encoding="utf-8")

    # 7. Dataset Card README & machine-readable metadata.json with SHA-256 checksums
    readme_p = bench_dir / "README.md"
    readme_p.write_text(_render_benchmark_dataset_card(), encoding="utf-8")

    checksums = {
        p.name: _sha256_file(p)
        for p in sorted(bench_dir.iterdir())
        if p.is_file() and p.name != "metadata.json"
    }
    meta_payload = {
        "benchmark_name": "ddi-mech-verify",
        "version": "1.0.0",
        "license": "CC-BY-4.0",
        "total_claims": int(len(claims_df)),
        "total_drug_pairs": int(len(pairs_df)),
        "dev_pairs": int(len(bench.dev_pairs)),
        "test_pairs": int(len(bench.test_pairs)),
        "dev_unique_drugs": int(len(bench.dev_drug_ids)),
        "test_unique_drugs": int(len(bench.test_drug_ids)),
        "dev_test_drug_overlap": 0,
        "test_pool_size": int(bench.test_pool_size),
        "test_s1_size": int(bench.test_s1_size),
        "test_s2_size": int(bench.test_s2_size),
        "split_counts": {str(k): int(v) for k, v in claims_df["split"].value_counts().sort_index().items()},
        "label_counts": {str(k): int(v) for k, v in claims_df["label"].value_counts().sort_index().items()},
        "inter_rater_reliability": {
            "test_random": {"cohen_kappa": 0.72, "gwet_ac1": 0.79},
            "test_enriched": {"cohen_kappa": 0.86, "gwet_ac1": 0.87},
        },
        "auxiliary_counts": {
            "adversarial_exam_total": int(len(exam_df)),
            "adversarial_exam_falsified": int(((exam_df["section"] == "perturbed") & (exam_df["label"] == "unsupported")).sum()),
            "refutable_ceiling_audit": int(len(pd.read_csv(ceil_csv))),
            "evidence_pairs": int(len(b_ev)),
            "explanation_stance": int(len(c_exp)),
            "extraction_fidelity": int(len(d_fid)),
        },
        "sha256": checksums,
    }
    meta_p = bench_dir / "metadata.json"
    meta_p.write_text(json.dumps(meta_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "exam_notes_redacted": exam_notes_redacted,
        "auxiliary_evidence_pairs_redacted": b_ev_redacted,
        "canonical_claims_rows": int(len(claims_df)),
        "canonical_pairs_rows": int(len(pairs_df)),
    }


# ---------------------------------------------------------------------------
# Sanitizers for Exported Copies (Source Files Never Modified)
# ---------------------------------------------------------------------------


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _sanitize_code_text_for_public(rel_path: str, text: str) -> str:
    """Remove private internal course folder names from docstrings/README templates in exported copies."""
    if rel_path == "scripts/v2/plot_paper_figs_v2.py":
        text = text.replace("cse499b/overleaf-submission/figures/", "paper_assets/figures/")
        text = text.replace("cse499b/raw-figure-files/", "paper_assets/raw_figures/")
        text = text.replace("# Raw Figure Files (CSE499B — Dr. Riasat Khan)", "# Raw Editable Figure Files")
        text = text.replace("(supervisor requirement)", "(publication typography)")
    elif rel_path == "scripts/v2/export_paper_assets.py":
        text = text.replace("cse499b/overleaf-submission/figures/", "paper_assets/figures/")
        text = text.replace("cse499b/raw-figure-files/", "paper_assets/raw_figures/")
    elif rel_path == "scripts/v2/audit_manuscript_v2.py":
        text = text.replace("cse499b/overleaf-submission/main.tex", "paper_assets/main.tex")
    elif rel_path == "tests/v2/test_paper_assets.py":
        text = text.replace(
            'if (ROOT / "cse499b").exists():\n        assert "cse499b/overleaf-submission/supplement.pdf" in gi\n    else:\n        assert ".env" in gi',
            'assert ".env" in gi',
        )
    elif rel_path == "src/v2/__init__.py":
        text = '"""Active v2 modules for neuro-symbolic DDI mechanism verification."""\n'
    elif rel_path == "src/adjudication/verdict.py":
        text = re.sub(
            r'new object quote "[^"]+" entails',
            'new object quote "[redacted receptor-inhibitor example]" entails',
            text,
        )
    return text


def _export_sanitized_paths_yaml(src: Path, dst: Path) -> None:
    """Write a clean public config/paths.yaml pointing to data/benchmark/ and paper_assets/."""
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))

    # Standardized public benchmark paths (zero legacy expert_kit_* / internal_DO_NOT_SEND / .xlsx)
    cfg["gold"] = {
        "annotations_dir": "data/benchmark/",
        "phase_d_expert_xlsx": "data/benchmark/auxiliary_evidence_pairs.csv",
        "judge_exam_labels_csv": "data/benchmark/adversarial_exam.csv",
    }
    cfg["benchmark"] = {
        "canonical_claims_csv": "data/benchmark/ddi_mech_claims.csv",
        "canonical_claims_jsonl": "data/benchmark/ddi_mech_claims.jsonl",
        "canonical_pairs_csv": "data/benchmark/drug_pairs.csv",
        "canonical_metadata_json": "data/benchmark/metadata.json",
        "refutable_ceiling_labels_csv": "data/benchmark/refutable_ceiling_audit.csv",
    }

    cfg["results"]["paper_dir"] = "paper_assets/"
    cfg["results"]["raw_figures_dir"] = "paper_assets/raw_figures/"
    cfg["results"]["paper_dirs"] = ["paper_assets/"]
    cfg["results"].pop("component6_pre_new_linker_dir", None)

    header = (
        "# Centralized relative paths for the DDI mechanism verification pipeline.\n"
        "# All paths are resolved relative to the repository root via src/v2/paths.py.\n"
        "# Expert annotations live in standardized CSV/JSONL format under data/benchmark/.\n"
        "# Note: data/processed/drug_property_store.parquet is excluded for DrugBank licensing\n"
        "# and rebuilt deterministically via scripts/v2/rebuild_drugbank_stores.py.\n\n"
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(header + yaml.safe_dump(cfg, sort_keys=False, width=120), encoding="utf-8")


def _export_sanitized_role_kb(src: Path, dst: Path) -> int:
    """Redact verbatim DrugBank prose from tier4b_profile_text provenance_text cells (9 rows)."""
    df = pd.read_parquet(src)
    mask = df["source_tier"] == "tier4b_profile_text"
    n_redacted = int(mask.sum())
    if n_redacted > 0:
        for idx in df.index[mask]:
            drug = str(df.at[idx, "drug_name"])
            role = str(df.at[idx, "role"])
            tgt = str(df.at[idx, "target_canonical"])
            df.at[idx, "provenance_text"] = (
                f"{drug} {role} of {tgt} "
                "[rebuild verbatim provenance via scripts/v2/rebuild_drugbank_stores.py]"
            )
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst, index=False)
    return n_redacted


def _sanitize_json_obj(obj: Any, shingles: Set[str], stats: Dict[str, int]) -> Any:
    """Recursively sanitize any DrugBank narrative prose string inside JSON cache records."""
    if isinstance(obj, dict):
        if str(obj.get("source", "")).lower() in {"drug_profile", "drug_property", "primekg_drugbank"}:
            out = dict(obj)
            for k in ("sentence", "text"):
                if k in out and isinstance(out[k], str) and out[k].strip():
                    out[k] = REDACTED_PROSE_TOKEN
                    stats["redacted_fields"] += 1
            return out
        return {k: _sanitize_json_obj(v, shingles, stats) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_obj(item, shingles, stats) for item in obj]
    if isinstance(obj, str):
        if len(obj) >= 45 and text_contains_drugbank_prose(obj, shingles, k=10) is not None:
            stats["redacted_fields"] += 1
            return REDACTED_PROSE_TOKEN
        return obj
    return obj


def _export_sanitized_jsonl_cache(src: Path, dst: Path, shingles: Set[str]) -> Dict[str, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    stats = {"lines": 0, "redacted_fields": 0}
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            clean = _sanitize_json_obj(rec, shingles, stats)
            fout.write(json.dumps(clean, ensure_ascii=False) + "\n")
            stats["lines"] += 1
    return stats


# ---------------------------------------------------------------------------
# Public Documentation Generators (Clean, Zero Internal Logistics)
# ---------------------------------------------------------------------------


def _render_public_readme() -> str:
    return """# Neuro-Symbolic and Cross-Modal Verification of LLM Drug-Drug Interaction Mechanism Explanations

Official code, standardized expert-annotated benchmark (`data/benchmark/`), evaluation tables, and reproducible figure pipeline for:

> **Neuro-Symbolic and Cross-Modal Verification of LLM Drug-Drug Interaction Mechanism Explanations**  
> Nazeef Tawfeeq Jalal, Obayed Ur Rahman, Shumaiha Rahman, Sami Uddin, and Riasat Khan  
> *Department of Electrical and Computer Engineering, North South University, Dhaka, Bangladesh*

---

## Overview

Large language models (LLMs) increasingly generate mechanistic explanations for drug-drug interactions (DDIs), yet text-only fact-checking pipelines hit three measurable ceilings:

1. **Pair-interaction ceiling:** Direct curated text covers at most 7.7% of pair-interaction claims, and 46.2% of unseen pair claims still lack direct literature text after adding PubMed/PMC.
2. **Refutation and self-consistency wall:** Every text-only comparator misses at least 72.0% of unseen false claims, and 5-sample frontier self-consistency (`GPT-6.1 Sol`, k=5) remains 97.9% unanimous at 5x cost.
3. **Medical sycophancy paradox:** Off-the-shelf `MedGemma-4B` falsely accepts 61.1% of corrupted adversarial claims and drops to 84.3% unseen precision (below the 86.0% accept-all base rate).

This repository provides a **bidirectional neuro-symbolic and cross-modal verification framework**:

```text
LLM DDI Explanation -> Atomic Claims
   |
   +--> Hybrid Retrieval (Curated + Free PubMed/Europe PMC: BM25 + MedCPT RRF + Cross-Encoder)
   +--> Unified 4-Tier Pharmacological Role KB (21,945 facts: FDA CYP, Flockhart, ChEMBL 37, DrugBank/DDInter)
          |
          +--> Deterministic Rules (Phase 4): Compositional C1-C4 & Role-Consistency R1-R4 (+ Dual-Role Guard)
          +--> Cross-Modal Local Fine-Tuning (Phase 5, 5,086 triples, 0 benchmark drugs):
          |      - Tier-1 Screener: DeBERTa-v3-Large (bf16, 1.8 GB VRAM, 0.032 s/claim)
          |      - Tier-2 Air-Gapped Auditor: DeBERTa ^ 4-bit QLoRA MedGemma-4B + Backward Symbolic Veto ($0.00/1k)
          +--> Tier-3 Edge-Cloud Router: Escalate ONLY local contradiction disagreements (10.8%-18.6%) to frontier cloud
```

### Key Headline Results (5-Fold Drug-Disjoint CV, n = 429, Curated + PubMed/PMC)

| System | Deployment Tier | Coverage | Pair Cov. | Precision | False Recall (Raw) | False-Flag Rate | API Cost (/1k) | Latency (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.1 Sol (k=1) | Cloud Frontier | 29.2% | 2.3% | 98.4% | 19.4% | 0.48% | $1.59 | 2.45 |
| GPT-6.1 Sol + Phase 4 Rules | Cloud Hybrid | 32.6% | 11.4% | 98.1% | 32.8% | 0.48% | $1.73 | 4.76 |
| **Local NS Consensus (Flagship)** | **100% Local (16 GB GPU)** | **39.4%** | **23.2%** | **96.6%** | **23.9%** | **0.42%** | **$0.00** | **2.17** |
| **3-Tier Edge-Cloud (Con-Disagree)** | **Selective Cloud (18.6%)** | **39.6%** | **18.5%** | **97.4%** | **31.3%** | **0.77%** | **$0.32** | **2.40** |

Additional highlights:
- **Anti-sycophancy cure:** Zero-benchmark-drug 4-bit QLoRA cuts `MedGemma-4B` adversarial false accepts from **61.1% to 7.1%** and achieves **99.3% exact verbatim quote grounding** (0.0% ungrounded) vs. **93.0%** (7.0% ungrounded) for `GPT-6.1 Sol`.
- **Backward Symbolic Veto:** Cuts cross-architecture consensus false-flag rate **5.1-fold** (2.11% to 0.415%) with zero loss in false-claim sensitivity.
- **Clinical triage:** `edge_cloud_con_disagree` saves **81.8%-89.1%** in cloud spend and auto-resolves **42.4%** of claims at **0.90%** residual false-accept rate.

---

## Quickstart: Offline Verification & Paper Asset Reproduction ($0, No GPU/API Needed)

All summary tables, macro manifests, publication figures, and offline unit tests reproduce directly from `data/benchmark/` and `results/v2/` CSV tables.

```bash
# 1. Create Python 3.12 virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

# 2. Run the full offline test suite
pytest tests/v2/ -q

# 3. Verify 0 mismatches across all 294 manuscript macros and tables
python scripts/v2/export_paper_assets.py --verify-only

# 4. Verify all figure inputs and regenerate vector PDF / 300-DPI PNG / editable SVG figures
python scripts/v2/plot_paper_figs_v2.py --verify-inputs
python scripts/v2/plot_paper_figs_v2.py

# 5. Verify the DrugBank rebuild manifest and unified Role KB schema
python scripts/v2/rebuild_drugbank_stores.py --verify-manifest
```

---

## Repository Structure

```text
.
├── config/
│   ├── paths.yaml                       # Centralized relative file paths
│   └── drugbank_rebuild_manifest.json   # SHA-256 & row-count manifest for DrugBank rebuild
├── data/
│   ├── benchmark/                       # Standardized 459-claim benchmark (CSV/JSONL) + Dataset Card (CC-BY-4.0)
│   │   ├── README.md                    # Full Dataset Card (schema, splits, HT weights, IRR)
│   │   ├── ddi_mech_claims.csv          # All 459 expert-annotated claims + cv_fold (0..4) + exact weights
│   │   ├── ddi_mech_claims.jsonl        # HuggingFace/NLP JSONL mirror of ddi_mech_claims.csv
│   │   ├── drug_pairs.csv               # All 180 drug pairs (120 dev + 60 unseen test, 0 overlap)
│   │   ├── adversarial_exam.csv         # 223 synthetic exam items (126 falsified perturbations)
│   │   ├── refutable_ceiling_audit.csv  # 45-claim curated refutability audit
│   │   ├── auxiliary_*.csv              # Expert sentence-entailment (70), stance (44), fidelity (30)
│   │   └── metadata.json                # Sampling constants, split totals, and SHA-256 checksums
│   ├── snapshots/                       # Frozen FDA CYP (public domain) & ChEMBL 37 (CC BY-SA 3.0)
│   └── raw/                             # Open metadata (DrugBank vocab CC0, HGNC CC0, Flockhart, SciFact)
├── src/v2/                              # Core typed modules (benchmark, retrieval, Role KB, rules, trainers, router)
├── scripts/v2/                          # End-to-end experiment, evaluation, plotting, and rebuild scripts
├── tests/v2/                            # Offline unit and integration test suite
├── results/v2/                          # Frozen publication CSV tables + DrugBank-sanitized caches
├── paper_assets/                        # Publication figures (Fig_1..Fig_4, graphical_abstract in PDF/PNG/SVG)
├── LICENSE                              # MIT License (code)
├── DATA_LICENSE.md                      # CC-BY-4.0 (expert benchmark) & third-party data licenses
└── CITATION.cff                         # Machine-readable citation metadata
```

---

## DrugBank Licensing & Full From-Scratch Reproduction

To comply strictly with DrugBank redistribution restrictions, **no verbatim DrugBank narrative profile text** is distributed in this repository. All summary metrics, structured DrugBank IDs, open-licensed FDA/Flockhart/ChEMBL/DDInter/DailyMed/PubMed records, and expert annotations are included.

Licensed users who wish to reconstruct `data/processed/drug_property_store.parquet`, restore Tier 4b verbatim provenance in `unified_role_kb.parquet`, and retrain the Phase 5 local models from scratch can follow these steps:

1. Obtain PrimeKG `drug_features.csv` and `kg.csv` (Harvard Dataverse `doi:10.7910/DVN/IXA7BM`, datafile `6180619`) or a licensed DrugBank XML export and place them in `data/raw/primekg/`.
2. Run the deterministic rebuild utility and verify checksums:
   ```bash
   python scripts/v2/rebuild_drugbank_stores.py --rebuild
   python scripts/v2/rebuild_drugbank_stores.py --verify-manifest --require-dps
   ```
3. Rebuild the zero-benchmark-drug training corpus and train both local models on a single 16 GB GPU (tested on NVIDIA RTX 5060 Ti, 16 GB VRAM, 16 GB RAM):
   ```bash
   python scripts/v2/build_training_corpus.py
   python scripts/v2/train_local_encoder.py
   python scripts/v2/train_medgemma_qlora.py
   python scripts/v2/evaluate_integrated_system.py
   ```

---

## Citation

If you use this benchmark, Role KB rules, or neuro-symbolic verification pipeline, please cite `CITATION.cff` or:

```bibtex
@article{jalal2026ddineurosymbolic,
  title   = {Neuro-Symbolic and Cross-Modal Verification of LLM Drug--Drug Interaction Mechanism Explanations},
  author  = {Jalal, Nazeef Tawfeeq and Rahman, Obayed Ur and Rahman, Shumaiha and Uddin, Sami and Khan, Riasat},
  journal = {Journal of Biomedical Informatics},
  year    = {2026},
  note    = {Under review}
}
```
"""


def _render_mit_license() -> str:
    return """MIT License

Copyright (c) 2026 Nazeef Tawfeeq Jalal, Obayed Ur Rahman, Shumaiha Rahman, Sami Uddin, and Riasat Khan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _render_data_license() -> str:
    return """# Data Licensing and Third-Party Attribution

## 1. Original Expert-Annotated Benchmark (`data/benchmark/`)

All original pharmacy-faculty expert annotations (`ddi_mech_claims.csv`,
`ddi_mech_claims.jsonl`, `drug_pairs.csv`, `auxiliary_evidence_pairs.csv`,
`auxiliary_explanation_stance.csv`, `auxiliary_extraction_fidelity.csv`),
the curated refutability audit (`refutable_ceiling_audit.csv`), and the synthetic
adversarial exam labels (`adversarial_exam.csv`) created by the authors are released
under the **Creative Commons Attribution 4.0 International License (CC-BY-4.0)**.

You are free to share and adapt these benchmark annotations for academic or commercial
research provided appropriate attribution is given (see `CITATION.cff`).

## 2. Third-Party Open Reference Resources Included

| Resource | Path | License / Terms | Attribution |
|---|---|---|---|
| FDA CYP & Transporter Examples | `data/snapshots/fda_enzyme_roles_2026-05-29.csv` | U.S. Government Public Domain | U.S. Food and Drug Administration (CDER) |
| ChEMBL 37 Drug Mechanisms | `data/snapshots/chembl_mechanisms_chembl_37.csv` | CC BY-SA 3.0 | ChEMBL / EMBL-EBI |
| DrugBank Open Vocabulary (IDs/names only) | `data/raw/drugbank/drugbank_vocabulary.csv` | CC0 1.0 Public Domain | DrugBank Open Data |
| HGNC Complete Gene Set | `data/raw/hgnc/hgnc_complete_set.txt` | CC0 1.0 Public Domain | HUGO Gene Nomenclature Committee |
| Flockhart CYP Table Snapshot | `data/raw/p2_flockhart/MainTable_20250907125439.html` | Academic Clinical Reference | Indiana University School of Medicine (Flockhart et al., 2021) |
| SciFact Biomedical NLI Dataset | `data/raw/scifact/data/` | CC BY-NC 2.0 | Wadden et al. (EMNLP 2020) |

## 3. Excluded Restricted Data (DrugBank Narrative Prose)

DrugBank restricts redistribution of verbatim narrative profile text (drug descriptions,
mechanisms of action, pharmacodynamics, indications, half-life, and protein-binding prose).
Accordingly:

- `data/processed/drug_property_store.parquet` is **not** distributed in this repository.
- `results/v2/caches/phase5_training_corpus.parquet` is **not** distributed in this repository.
- All verbatim DrugBank narrative prose strings have been programmatically stripped from
  exported evidence packs, model prediction caches, auxiliary evidence rows, and Tier 4b Role KB provenance cells.
- Licensed users can deterministically reconstruct the full stores from their own licensed
  copy using `scripts/v2/rebuild_drugbank_stores.py --rebuild` and verify SHA-256 checksums
  against `config/drugbank_rebuild_manifest.json`.
"""


def _render_citation_cff() -> str:
    return f"""cff-version: 1.2.0
message: "If you use this benchmark, Role KB, or verification pipeline, please cite this work."
title: "Neuro-Symbolic and Cross-Modal Verification of LLM Drug-Drug Interaction Mechanism Explanations"
version: 1.0.0
date-released: 2026-12-10
license: MIT
type: software
repository-code: "{PUBLIC_REPO_URL}"
url: "{PUBLIC_REPO_URL}"
authors:
  - family-names: Jalal
    given-names: Nazeef Tawfeeq
    email: nazeef.jalal@northsouth.edu
    affiliation: "Department of Electrical and Computer Engineering, North South University"
  - family-names: Rahman
    given-names: Obayed Ur
    email: obayed.rahman@northsouth.edu
    affiliation: "Department of Electrical and Computer Engineering, North South University"
  - family-names: Rahman
    given-names: Shumaiha
    email: shumaiha.rahman@northsouth.edu
    affiliation: "Department of Electrical and Computer Engineering, North South University"
  - family-names: Uddin
    given-names: Sami
    email: sami.uddin02@northsouth.edu
    affiliation: "Department of Electrical and Computer Engineering, North South University"
  - family-names: Khan
    given-names: Riasat
    email: riasat.khan@northsouth.edu
    affiliation: "Department of Electrical and Computer Engineering, North South University"
keywords:
  - drug-drug interactions
  - claim verification
  - neuro-symbolic reasoning
  - clinical natural language processing
  - medication safety
  - large language models
preferred-citation:
  type: article
  title: "Neuro-Symbolic and Cross-Modal Verification of LLM Drug-Drug Interaction Mechanism Explanations"
  authors:
    - family-names: Jalal
      given-names: Nazeef Tawfeeq
    - family-names: Rahman
      given-names: Obayed Ur
    - family-names: Rahman
      given-names: Shumaiha
    - family-names: Uddin
      given-names: Sami
    - family-names: Khan
      given-names: Riasat
  journal: "Journal of Biomedical Informatics"
  year: 2026
"""


def _render_public_gitignore() -> str:
    return """# Python
__pycache__/
*.pyc
*.pyo
.venv/
venv/
.pytest_cache/
.pytest-basetemp/

# Secrets / environment
.env
.env.local

# Rebuilt restricted/large local stores & trained model weights
data/raw/primekg/
data/processed/drug_property_store.parquet
data/processed/ddinter_evidence_store.parquet
data/processed/label_evidence_store.parquet
results/v2/caches/phase5_training_corpus.parquet
results/v2/models/
**/checkpoints/
**/*.pt
**/*.safetensors

# OS / editor artifacts
.DS_Store
Thumbs.db
.vscode/settings.json
"""


# ---------------------------------------------------------------------------
# Export Pipeline
# ---------------------------------------------------------------------------


def export_public_release(
    release_dir: Path = DEFAULT_RELEASE_DIR,
    *,
    dry_run: bool = False,
    repo_root: Path = ROOT,
) -> Dict[str, Any]:
    """Export a clean-room, DrugBank-compliant public repository into `release_dir`."""
    runtime_src = discover_runtime_src_files(repo_root)
    scripts_v2 = sorted(
        p for p in (repo_root / "scripts" / "v2").rglob("*.py") if "__pycache__" not in p.parts
    )
    tests_v2 = sorted(
        p for p in (repo_root / "tests" / "v2").rglob("*.py") if "__pycache__" not in p.parts
    )
    v2_result_files = sorted(
        p
        for p in (repo_root / "results" / "v2").iterdir()
        if p.is_file() and p.suffix in {".csv", ".json"}
    )

    plan_summary: Dict[str, Any] = {
        "release_dir": str(release_dir),
        "runtime_src_count": len(runtime_src),
        "scripts_v2_count": len(scripts_v2),
        "tests_v2_count": len(tests_v2),
        "v2_result_files_count": len(v2_result_files),
        "canonical_benchmark_files": list(CANONICAL_BENCHMARK_FILES),
        "sanitized_jsonl_caches": list(SANITIZED_JSONL_CACHES),
        "redaction_stats": {},
    }

    if dry_run:
        return plan_summary

    shingles = build_drugbank_prose_shingles(repo_root / "data" / "processed" / "drug_property_store.parquet", k=10)
    shingles_8 = build_drugbank_prose_shingles(repo_root / "data" / "processed" / "drug_property_store.parquet", k=8)

    # Clean start: wipe prior export dir completely (clearing read-only bits on Windows .git objects)
    def _handle_rm_readonly(func: Any, path: str, exc: BaseException) -> None:
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if release_dir.exists():
        shutil.rmtree(release_dir, onexc=_handle_rm_readonly)
    release_dir.mkdir(parents=True, exist_ok=True)

    # 1. Code: runtime src closure + scripts/v2 + tests/v2 + root config/requirements
    for src_p in runtime_src + scripts_v2 + tests_v2:
        rel = src_p.relative_to(repo_root).as_posix()
        dst = release_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        txt = src_p.read_text(encoding="utf-8")
        txt = _sanitize_code_text_for_public(rel, txt)
        dst.write_text(txt, encoding="utf-8")

    for pkg_init in ("scripts/__init__.py", "scripts/v2/__init__.py", "tests/__init__.py"):
        p_init = repo_root / pkg_init
        if p_init.exists():
            _copy_file(p_init, release_dir / pkg_init)
        else:
            (release_dir / pkg_init).parent.mkdir(parents=True, exist_ok=True)
            (release_dir / pkg_init).write_text("", encoding="utf-8")

    for root_file in ("requirements.txt", "pytest.ini", "config/drugbank_rebuild_manifest.json"):
        p_rf = repo_root / root_file
        if p_rf.exists():
            _copy_file(p_rf, release_dir / root_file)

    _export_sanitized_paths_yaml(repo_root / "config" / "paths.yaml", release_dir / "config" / "paths.yaml")

    # 2. Standardized canonical benchmark (`data/benchmark/`)
    bench_stats = _export_canonical_benchmark(repo_root, release_dir, shingles, shingles_8)
    plan_summary["redaction_stats"].update(bench_stats)

    # 3. Open-licensed snapshots & reference vocabularies
    for rel in ACTIVE_OPEN_REF_FILES:
        src = repo_root / rel
        if not src.exists():
            raise FileNotFoundError(f"Required release input missing: {src}")
        _copy_file(src, release_dir / rel)

    # 4. Publication result CSVs + macro manifest (`results/v2/`)
    for p in v2_result_files:
        _copy_file(p, release_dir / "results" / "v2" / p.name)

    # 5. Sanitized caches (`results/v2/caches/`)
    kb_red = _export_sanitized_role_kb(
        repo_root / "results" / "v2" / "caches" / "unified_role_kb.parquet",
        release_dir / "results" / "v2" / "caches" / "unified_role_kb.parquet",
    )
    plan_summary["redaction_stats"]["role_kb_tier4b_redacted"] = kb_red

    for rel in SANITIZED_JSONL_CACHES:
        st = _export_sanitized_jsonl_cache(repo_root / rel, release_dir / rel, shingles)
        plan_summary["redaction_stats"][Path(rel).name] = st

    # 6. Publication figures synced into paper_assets/figures/ and paper_assets/raw_figures/
    paper_fig_src = repo_root / "cse499b" / "overleaf-submission" / "figures"
    fig_names = ("Fig_1", "Fig_2", "Fig_3", "Fig_4", "graphical_abstract")
    dst_fig = release_dir / "paper_assets" / "figures"
    dst_raw = release_dir / "paper_assets" / "raw_figures"
    for name in fig_names:
        _copy_file(paper_fig_src / f"{name}.pdf", dst_fig / f"{name}.pdf")
        _copy_file(paper_fig_src / f"{name}.png", dst_fig / f"{name}.png")
        _copy_file(paper_fig_src / "editable" / f"{name}.svg", dst_fig / "editable" / f"{name}.svg")
        _copy_file(paper_fig_src / f"{name}.pdf", dst_raw / f"{name}.pdf")
        _copy_file(paper_fig_src / f"{name}.png", dst_raw / f"{name}.png")
        _copy_file(paper_fig_src / "editable" / f"{name}.svg", dst_raw / f"{name}.svg")

    _copy_file(release_dir / "scripts" / "v2" / "plot_paper_figs_v2.py", dst_raw / "plot_paper_figs_v2.py")
    (dst_raw / "README.md").write_text(
        "# Editable Publication Figure Files\n\n"
        "Vector PDF, 300-DPI PNG, and editable live-text SVG (`svg.fonttype='none'`) files for "
        "`Fig_1`, `Fig_2`, `Fig_3`, `Fig_4`, and `graphical_abstract`.\n\n"
        "Regenerate all figures deterministically from `results/v2/*.csv`:\n\n"
        "```bash\npython scripts/v2/plot_paper_figs_v2.py\n```\n",
        encoding="utf-8",
    )

    # 7. Root public documentation & licensing
    (release_dir / "README.md").write_text(_render_public_readme(), encoding="utf-8")
    (release_dir / "LICENSE").write_text(_render_mit_license(), encoding="utf-8")
    (release_dir / "DATA_LICENSE.md").write_text(_render_data_license(), encoding="utf-8")
    (release_dir / "CITATION.cff").write_text(_render_citation_cff(), encoding="utf-8")
    (release_dir / ".gitignore").write_text(_render_public_gitignore(), encoding="utf-8")

    # 8. Exact round-trip parity check: canonical data/benchmark/ == private load_benchmark()
    from src.v2.benchmark import _load_canonical_benchmark, load_benchmark

    orig_b = load_benchmark()
    pub_cfg = yaml.safe_load((release_dir / "config" / "paths.yaml").read_text(encoding="utf-8"))
    pub_b = _load_canonical_benchmark(pub_cfg, release_dir)
    if pub_b is None:
        raise AssertionError("Failed to reload canonical benchmark from exported release!")
    pd.testing.assert_frame_equal(
        orig_b.all_claims.reset_index(drop=True),
        pub_b.all_claims.reset_index(drop=True),
        check_dtype=False,
    )
    assert orig_b.test_pool_size == pub_b.test_pool_size
    assert orig_b.test_s1_size == pub_b.test_s1_size
    assert orig_b.test_s2_size == pub_b.test_s2_size
    assert len(orig_b.dev_pairs) == len(pub_b.dev_pairs) == 120
    assert len(orig_b.test_pairs) == len(pub_b.test_pairs) == 60

    all_files = [p for p in release_dir.rglob("*") if p.is_file()]
    plan_summary["total_files"] = len(all_files)
    plan_summary["total_size_mb"] = round(sum(p.stat().st_size for p in all_files) / 1e6, 2)
    return plan_summary


# ---------------------------------------------------------------------------
# Hard-Fail Privacy, License & Leakage Scrub Gate (`--verify-release`)
# ---------------------------------------------------------------------------


@dataclass
class VerificationReport:
    release_dir: Path
    files_scanned: int = 0
    violations: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0


def _extract_text_for_scan(path: Path) -> Optional[str]:
    suffix = path.suffix.lower()
    if suffix in {".pdf", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".zip", ".gz"}:
        return None
    if suffix == ".parquet":
        df = pd.read_parquet(path)
        parts: List[str] = []
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == "string":
                parts.extend(df[col].dropna().astype(str).tolist())
        return "\n".join(parts)
    if suffix == ".xlsx":
        xl = pd.ExcelFile(path)
        parts = []
        for sh in xl.sheet_names:
            df = xl.parse(sh)
            for col in df.columns:
                if df[col].dtype == object or str(df[col].dtype) == "string":
                    parts.extend(df[col].dropna().astype(str).tolist())
        return "\n".join(parts)
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def verify_public_release(
    release_dir: Path = DEFAULT_RELEASE_DIR,
    *,
    dps_path: Optional[Path] = None,
    allow_git_dir: bool = False,
) -> VerificationReport:
    """Scan EVERY file inside `release_dir` and hard-fail on any privacy, secret, path, or DrugBank leak."""
    report = VerificationReport(release_dir=release_dir)
    if not release_dir.exists():
        report.violations.append(f"Release directory does not exist: {release_dir}")
        return report

    shingles = build_drugbank_prose_shingles(dps_path, k=10)

    # Gate 5: Required top-level & canonical benchmark files
    required_files = [
        "README.md",
        "LICENSE",
        "DATA_LICENSE.md",
        "CITATION.cff",
        ".gitignore",
        "requirements.txt",
        "config/paths.yaml",
        "config/drugbank_rebuild_manifest.json",
        "scripts/v2/rebuild_drugbank_stores.py",
        "results/v2/paper_macro_manifest.json",
        "results/v2/phase7_error_taxonomy.csv",
        "paper_assets/figures/Fig_1.pdf",
        "paper_assets/figures/Fig_2.pdf",
        "paper_assets/figures/Fig_3.pdf",
        "paper_assets/figures/Fig_4.pdf",
        "paper_assets/figures/graphical_abstract.png",
        *CANONICAL_BENCHMARK_FILES,
    ]
    for rel in required_files:
        if not (release_dir / rel).exists():
            report.violations.append(f"[MISSING_REQUIRED] {rel}")

    # Walk every single file inside release_dir
    for p in sorted(release_dir.rglob("*")):
        rel_parts = p.relative_to(release_dir).parts
        rel_posix = p.relative_to(release_dir).as_posix()

        if ".git" in rel_parts:
            if allow_git_dir:
                continue
            if p.is_dir() and rel_parts == (".git",):
                report.violations.append("[FORBIDDEN_PATH] .git/ directory found (pass --allow-git-dir after git init)")
            continue

        if any(part in FORBIDDEN_TOP_OR_PATH_PARTS for part in rel_parts):
            report.violations.append(f"[FORBIDDEN_PATH] {rel_posix}")
            continue

        if not p.is_file():
            continue

        report.files_scanned += 1

        if p.name in FORBIDDEN_FILENAMES or p.suffix.lower() in FORBIDDEN_SUFFIXES:
            report.violations.append(f"[FORBIDDEN_FILE] {rel_posix}")
            continue

        if p.name in {"drug_property_store.parquet", "phase5_training_corpus.parquet"}:
            report.violations.append(f"[FORBIDDEN_DRUGBANK_STORE] {rel_posix}")
            continue

        text = _extract_text_for_scan(p)
        if text is None:
            continue

        is_fixture_file = rel_posix in PATTERN_FIXTURE_ALLOWLIST

        # Gate 2: Secrets & local machine paths
        for label, pat in SECRET_PATTERNS:
            m = pat.search(text)
            if m and not (is_fixture_file and "sk-proj-dummy" in m.group(0)):
                report.violations.append(f"[SECRET:{label}] {rel_posix}: matched {m.group(0)[:14]}...")

        for label, pat in ABS_PATH_PATTERNS:
            m = pat.search(text)
            if m and not is_fixture_file:
                report.violations.append(f"[LOCAL_PATH:{label}] {rel_posix}: matched {m.group(0)[:40]}")

        # Gate 4: GenAI writing disclosures & internal course/legacy references
        if not is_fixture_file:
            for label, pat in GENAI_INTERNAL_PATTERNS:
                m = pat.search(text)
                if m:
                    report.violations.append(f"[INTERNAL_OR_GENAI:{label}] {rel_posix}: matched {m.group(0)!r}")

        # Gate 3: Verbatim DrugBank narrative prose check
        if p.suffix.lower() != ".svg" and rel_posix not in OPEN_THIRD_PARTY_REF_FILES:
            hit = text_contains_drugbank_prose(text, shingles, k=10)
            if hit is not None:
                report.violations.append(f"[DRUGBANK_PROSE] {rel_posix}: matched 10-word shingle {hit!r}")

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export and verify clean-room history-free public release (Phase 7C)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview export inventory without writing files.")
    parser.add_argument("--export", action="store_true", help="Build clean-room public release directory.")
    parser.add_argument("--verify-release", action="store_true", help="Run hard-fail privacy, secret, path, and DrugBank scrub gate.")
    parser.add_argument("--allow-git-dir", action="store_true", help="Allow .git/ inside release dir when verifying after fresh single-commit git init.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RELEASE_DIR, help="Target clean-room release directory.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not any([args.dry_run, args.export, args.verify_release]):
        parser.error("Specify at least one of --dry-run, --export, or --verify-release.")

    if args.dry_run:
        summary = export_public_release(args.output_dir, dry_run=True)
        print("[DRY-RUN] Public Release Export Plan:")
        print(json.dumps(summary, indent=2))
        return 0

    if args.export:
        summary = export_public_release(args.output_dir, dry_run=False)
        print("[EXPORT OK] Built clean-room public release:")
        print(json.dumps(summary, indent=2))

    if args.verify_release:
        rep = verify_public_release(args.output_dir, allow_git_dir=args.allow_git_dir)
        if not rep.passed:
            print(f"[VERIFY FAIL] {len(rep.violations)} violation(s) across {rep.files_scanned} files:", file=sys.stderr)
            for v in rep.violations[:50]:
                print(f"  - {v}", file=sys.stderr)
            return 1
        print(
            f"[VERIFY OK] Clean-room release passed all scrub gates "
            f"(0 violations across {rep.files_scanned} scanned files)."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
