# DDI Mechanism Verification Benchmark (`data/benchmark/`)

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
