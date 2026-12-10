# Data Licensing and Third-Party Attribution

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
