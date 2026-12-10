# Neuro-Symbolic and Cross-Modal Verification of LLM Drug-Drug Interaction Mechanism Explanations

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
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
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
