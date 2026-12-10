"""Materialize the Phase 4 Unified Pharmacological Role KB and preview neural parser cost ($0).

Reads all input/output paths from `config/paths.yaml`. Never makes any OpenAI or network call.

Outputs:
  - `results/v2/caches/unified_role_kb.parquet`
  - `results/v2/role_kb_summary.csv`

Usage (PowerShell 5.1):
  .venv\\Scripts\\python.exe scripts/v2/build_role_kb.py --estimate-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.adversarial_exam import load_or_build_adversarial_exam_packs
from src.v2.benchmark import load_benchmark
from src.v2.claim_parser import (
    ClaimFrameCache,
    ClaimInput,
    estimate_neural_parse_cost,
)
from src.v2.paths import resolve_path
from src.v2.role_kb import TIER3_CHEMBL, build_and_save_role_kb


def _collect_all_claim_inputs(config_path: Path | None = None) -> list[ClaimInput]:
    """Collect the 459 unified benchmark claims + 126 adversarial exam claims (585 total)."""
    bench = load_benchmark(config_path=config_path)
    claims: list[ClaimInput] = []
    for row in bench.all_claims.itertuples(index=False):
        claims.append(
            ClaimInput(
                claim_id=str(row.claim_id),
                claim_text=str(row.claim_text or ""),
                drug_a=str(row.drug_a or ""),
                drug_a_id=str(row.drug_a_id or ""),
                drug_b=str(row.drug_b or ""),
                drug_b_id=str(row.drug_b_id or ""),
                subject=str(row.subject or ""),
                relation=str(row.relation or ""),
                object=str(row.object or ""),
                subject_id=str(row.subject_id or ""),
                object_id=str(row.object_id or ""),
                claim_type=str(row.claim_type or ""),
                assertion_kind=str(row.assertion_kind or ""),
            )
        )

    exam_packs = load_or_build_adversarial_exam_packs(config_path=config_path)
    for pack in exam_packs:
        claims.append(
            ClaimInput(
                claim_id=str(pack.item_id),
                claim_text=str(pack.claim_text or ""),
                drug_a=str(pack.drug_a or ""),
                drug_b=str(pack.drug_b or ""),
            )
        )
    return claims


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Unified Pharmacological Role KB (Tiers 1-4c) and estimate Phase 4 neural parser cost."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional override path to config/paths.yaml.",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Dry-run preview of neural claim-frame parsing spend (zero OpenAI calls).",
    )
    parser.add_argument(
        "--skip-tier4c",
        action="store_true",
        help="Build without Tier 4c DDInter/DailyMed single-drug extraction (debugging only).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    bench = load_benchmark(config_path=args.config)
    dev_drug_ids = set(bench.dev["drug_a_id"].dropna().astype(str)) | set(
        bench.dev["drug_b_id"].dropna().astype(str)
    )
    dev_drug_ids.discard("")
    bench.assert_no_test_drug_leakage(dev_drug_ids)

    print(f"[Phase 4A] Building Unified Structured Pharmacological Role KB (Dev drugs = {len(dev_drug_ids)})...")
    kb, summary_df, parquet_path, summary_path = build_and_save_role_kb(
        dev_drug_ids=dev_drug_ids,
        config_path=args.config,
        include_tier4c=not args.skip_tier4c,
    )
    elapsed = time.perf_counter() - t0

    df = kb.to_dataframe()
    n_null_dbid = int((df["drugbank_id"].isna() | (df["drugbank_id"].astype(str).str.strip() == "")).sum())
    n_null_role = int((df["role"].isna() | (df["role"].astype(str).str.strip() == "")).sum())
    n_pk_drugs = len(kb.unique_drugs(domain="pk"))
    n_chembl_drugs = len(kb.filter_tiers([TIER3_CHEMBL]).unique_drugs())

    print(f"[Phase 4A] Built {len(kb):,} role facts in {elapsed:.2f}s")
    print(f"  Parquet : {parquet_path}")
    print(f"  Summary : {summary_path}")
    print(f"  Checks  : null_drugbank_id={n_null_dbid}, null_role={n_null_role}, pk_drugs={n_pk_drugs:,}, chembl_drugs={n_chembl_drugs:,}")
    print()
    print(summary_df.to_string(index=False))

    if n_null_dbid != 0 or n_null_role != 0:
        raise AssertionError(f"KB invariant failed: null_drugbank_id={n_null_dbid}, null_role={n_null_role}")
    if n_pk_drugs < 1600:
        raise AssertionError(f"KB invariant failed: unique PK drugs {n_pk_drugs} < 1,600")
    if n_chembl_drugs < 4300:
        raise AssertionError(f"KB invariant failed: unique ChEMBL drugs {n_chembl_drugs} < 4,300")

    # Zero-API neural claim-frame cost preview across 459 benchmark + 126 adversarial exam = 585 claims
    claims = _collect_all_claim_inputs(config_path=args.config)
    cache_path = resolve_path("v2_caches", "phase4_claim_frames_cache_jsonl", args.config)
    cache = ClaimFrameCache(cache_path)
    est = estimate_neural_parse_cost(claims, cache=cache)

    print()
    print("[Phase 4A] Neural Claim-Frame Parser Cost Preview (--estimate-only, ZERO API calls made):")
    print(f"  Model             : {est.model}")
    print(f"  Total claims      : {est.n_total} (459 benchmark + 126 adversarial exam)")
    print(f"  Already cached    : {est.n_cached}")
    print(f"  Calls needed      : {est.n_to_call}")
    print(f"  Est. input tokens : {est.est_input_tokens:,}")
    print(f"  Est. output tokens: {est.est_output_tokens:,}")
    print(f"  Est. OpenAI spend : ${est.est_cost_usd:.4f} (hard cap: $0.15)")
    if est.est_cost_usd > 0.15:
        raise AssertionError(f"Projected spend ${est.est_cost_usd:.4f} exceeds hard $0.15 cap!")
    print("[Phase 4A] OK — all KB invariants and spend preview passed.")


if __name__ == "__main__":
    main()
