"""Materialize the strictly zero-benchmark-drug Phase 5 cross-modal training corpus (Sub-Phase 5A).

Reads centralized paths from `config/paths.yaml`, constructs all 5 buckets strictly on
non-benchmark drugs (`0/342` Dev∪Test drugs, `0/459` benchmark claims), enforces hard ID
and stopword-guarded surface-name anti-leakage gates, logs per-term drop counts, and saves:
  - `results/v2/caches/phase5_training_corpus.parquet`
  - `results/v2/phase5_corpus_summary.csv`
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.paths import resolve_path
from src.v2.training_corpus import (
    CorpusBuildConfig,
    LABEL_CONTRADICTED,
    LABEL_INSUFFICIENT,
    LABEL_SUPPORTED,
    build_phase5_training_corpus,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 5 zero-benchmark-drug training corpus.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--val-fraction", type=float, default=0.15, help="Drug-disjoint val fraction (default: 0.15).")
    parser.add_argument("--config", type=str, default=None, help="Optional alternate paths.yaml path.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = CorpusBuildConfig(seed=args.seed, val_fraction=args.val_fraction)
    report = build_phase5_training_corpus(cfg=cfg, config_path=args.config)

    parquet_path = resolve_path("v2_caches", "phase5_training_corpus_parquet", args.config)
    summary_path = resolve_path("v2_results", "phase5_corpus_summary_csv", args.config)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    report.df.to_parquet(parquet_path, index=False)
    report.summary_df.to_csv(summary_path, index=False)

    elapsed = time.perf_counter() - t0
    df = report.df
    n = len(df)
    n_sup = int((df["label"] == LABEL_SUPPORTED).sum())
    n_con = int((df["label"] == LABEL_CONTRADICTED).sum())
    n_ins = int((df["label"] == LABEL_INSUFFICIENT).sum())

    print(f"=== Phase 5A Zero-Benchmark-Drug Training Corpus Built ({elapsed:.1f}s) ===")
    print(f"Saved parquet : {parquet_path} ({n:,} rows)")
    print(f"Saved summary : {summary_path}")
    print(
        f"Class balance : SUPPORTED={n_sup} ({n_sup / n:.1%}), "
        f"CONTRADICTED={n_con} ({n_con / n:.1%}), "
        f"INSUFFICIENT={n_ins} ({n_ins / n:.1%})"
    )
    print(f"SciFact dev-only doc_ids excluded : {report.scifact_dev_docs_excluded}")
    print(f"Post-generation leakage filter    : dropped_by_id={report.dropped_by_id}, dropped_by_name={report.dropped_by_name}")
    if report.top_dropped_terms:
        print("Top dropped benchmark drug surface terms:")
        for term, cnt in report.top_dropped_terms[:15]:
            print(f"  - {term}: {cnt}")
    print("\nBucket Summary:")
    print(report.summary_df.to_string(index=False))

    # Hard exit-gate verification
    all_row = report.summary_df[report.summary_df["source_bucket"] == "ALL_BUCKETS"].iloc[0]
    assert int(all_row["n_bench_drug_id_overlaps"]) == 0, "Benchmark drug ID overlap != 0!"
    assert int(all_row["n_bench_drug_name_overlaps"]) == 0, "Benchmark drug name overlap != 0!"
    assert n >= 4500, f"Expected >= 4,500 corpus rows, got {n}"
    assert min(n_sup, n_con, n_ins) / n >= 0.25, "Expected >= 25% share for each class!"
    print("\n[PASS] All Phase 5A corpus integrity and anti-leakage assertions passed!")


if __name__ == "__main__":
    main()
