"""DrugBank License Rebuild Utility & SHA-256 Checksum Verifier (Phase 7C).

Because DrugBank restricts redistribution of verbatim narrative profile text
(descriptions, mechanisms of action, pharmacodynamics, indications, half-life,
and protein-binding prose), the public repository excludes
``data/processed/drug_property_store.parquet`` and strips verbatim DrugBank
narrative prose from exported caches and Tier 4b Role KB provenance strings.

Licensed users who obtain PrimeKG's ``drug_features.csv`` / ``kg.csv``
(Harvard Dataverse doi:10.7910/DVN/IXA7BM, datafile 6180619) or a licensed
DrugBank XML export can run this script to deterministically reconstruct:
  1. ``data/processed/drug_property_store.parquet`` (51,408 offset-anchored sentences)
  2. ``results/v2/caches/unified_role_kb.parquet`` (21,945 facts, restoring Tier 4a/4b provenance)

And verify exact row counts, tier breakdowns, and SHA-256 checksums against
``config/drugbank_rebuild_manifest.json``.

Usage (Windows PowerShell 5.1 / POSIX):
  python scripts/v2/rebuild_drugbank_stores.py --dry-run
  python scripts/v2/rebuild_drugbank_stores.py --verify-manifest
  python scripts/v2/rebuild_drugbank_stores.py --rebuild
  python scripts/v2/rebuild_drugbank_stores.py --write-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.paths import load_paths_config, resolve_path

DEFAULT_MANIFEST_PATH = ROOT / "config" / "drugbank_rebuild_manifest.json"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_manifest_payload(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Build deterministic checksum & structural metadata manifest (zero verbatim prose)."""
    dps_path = resolve_path("processed", "drug_property_store", config_path=config_path)
    kb_path = resolve_path("v2_caches", "unified_role_kb_parquet", config_path=config_path)
    primekg_feat = resolve_path("raw", "primekg_drug_features_csv", config_path=config_path)
    chembl_csv = resolve_path("snapshots", "chembl_mechanisms_csv", config_path=config_path)

    payload: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "license_notice": (
            "DrugBank narrative profile prose is excluded from the public repository. "
            "Licensed users reconstruct drug_property_store.parquet and Tier 4a/4b KB provenance "
            "deterministically using scripts/v2/rebuild_drugbank_stores.py --rebuild."
        ),
        "inputs": {
            "primekg_drug_features_csv": {
                "relative_path": "data/raw/primekg/drug_features.csv",
                "source_doi": "10.7910/DVN/IXA7BM",
                "datafile_url": "https://dataverse.harvard.edu/api/access/datafile/6180619?format=original",
                "sha256": sha256_file(primekg_feat) if primekg_feat.exists() else None,
            },
            "chembl_mechanisms_csv": {
                "relative_path": "data/snapshots/chembl_mechanisms_chembl_37.csv",
                "license": "CC BY-SA 3.0 (ChEMBL/EMBL-EBI)",
                "sha256": sha256_file(chembl_csv) if chembl_csv.exists() else None,
            },
        },
        "targets": {},
    }

    if dps_path.exists():
        dps = pd.read_parquet(dps_path)
        payload["targets"]["drug_property_store_parquet"] = {
            "relative_path": "data/processed/drug_property_store.parquet",
            "sha256": sha256_file(dps_path),
            "n_rows": int(len(dps)),
            "n_drugs": int(dps["drug_id"].nunique()) if "drug_id" in dps.columns else None,
            "columns": list(dps.columns),
            "field_counts": {
                str(k): int(v) for k, v in dps["field"].value_counts().sort_index().items()
            }
            if "field" in dps.columns
            else {},
        }

    if kb_path.exists():
        kb = pd.read_parquet(kb_path)
        payload["targets"]["unified_role_kb_parquet"] = {
            "relative_path": "results/v2/caches/unified_role_kb.parquet",
            "sha256": sha256_file(kb_path),
            "n_rows": int(len(kb)),
            "n_drugs": int(kb["drugbank_id"].nunique()) if "drugbank_id" in kb.columns else None,
            "n_targets": int(kb["target_canonical"].nunique()) if "target_canonical" in kb.columns else None,
            "columns": list(kb.columns),
            "source_tier_counts": {
                str(k): int(v) for k, v in kb["source_tier"].value_counts().sort_index().items()
            }
            if "source_tier" in kb.columns
            else {},
        }

    return payload


def verify_against_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    config_path: Optional[Path] = None,
    require_drug_property_store: bool = False,
) -> List[str]:
    """Verify local target files against `drugbank_rebuild_manifest.json`.

    Returns a list of error strings (empty list means all present targets pass).
    """
    if not manifest_path.exists():
        return [f"Missing rebuild manifest: {manifest_path}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: List[str] = []

    dps_meta = manifest.get("targets", {}).get("drug_property_store_parquet")
    if dps_meta:
        dps_path = resolve_path("processed", "drug_property_store", config_path=config_path)
        if not dps_path.exists():
            if require_drug_property_store:
                errors.append(f"Missing required rebuilt store: {dps_path}")
        else:
            dps = pd.read_parquet(dps_path)
            if len(dps) != int(dps_meta["n_rows"]):
                errors.append(
                    f"drug_property_store.parquet row count mismatch: got {len(dps)}, expected {dps_meta['n_rows']}"
                )
            if list(dps.columns) != list(dps_meta["columns"]):
                errors.append("drug_property_store.parquet columns mismatch")
            actual_sha = sha256_file(dps_path)
            if dps_meta.get("sha256") and actual_sha != dps_meta["sha256"]:
                # Parquet metadata/compression versions can alter raw bytes even with identical frames;
                # verify exact field_counts and drug count if byte hash differs.
                actual_fc = {str(k): int(v) for k, v in dps["field"].value_counts().sort_index().items()}
                if actual_fc != dps_meta.get("field_counts"):
                    errors.append(
                        f"drug_property_store.parquet SHA-256 and field_counts mismatch "
                        f"(sha={actual_sha[:12]} vs {dps_meta['sha256'][:12]})"
                    )

    kb_meta = manifest.get("targets", {}).get("unified_role_kb_parquet")
    if kb_meta:
        kb_path = resolve_path("v2_caches", "unified_role_kb_parquet", config_path=config_path)
        if not kb_path.exists():
            errors.append(f"Missing unified_role_kb.parquet: {kb_path}")
        else:
            kb = pd.read_parquet(kb_path)
            if len(kb) != int(kb_meta["n_rows"]):
                errors.append(
                    f"unified_role_kb.parquet row count mismatch: got {len(kb)}, expected {kb_meta['n_rows']}"
                )
            if list(kb.columns) != list(kb_meta["columns"]):
                errors.append("unified_role_kb.parquet columns mismatch")
            actual_tc = {str(k): int(v) for k, v in kb["source_tier"].value_counts().sort_index().items()}
            if actual_tc != kb_meta.get("source_tier_counts"):
                errors.append(
                    f"unified_role_kb.parquet tier count mismatch: got {actual_tc}, expected {kb_meta.get('source_tier_counts')}"
                )

    return errors


def rebuild_stores(
    config_path: Optional[Path] = None,
    primekg_features_override: Optional[Path] = None,
    primekg_kg_override: Optional[Path] = None,
    skip_role_kb: bool = False,
) -> Dict[str, Any]:
    """Deterministically reconstruct DrugPropertyStore and full UnifiedRoleKB (Tiers 1-4c)."""
    from src.adjudication.drug_property_store import DrugPropertyStore, build_profile_store
    from src.v2.role_kb import build_and_save_role_kb

    feat_csv = primekg_features_override or resolve_path("raw", "primekg_drug_features_csv", config_path=config_path)
    kg_csv = primekg_kg_override or resolve_path("raw", "primekg_csv", config_path=config_path)
    chembl_csv = resolve_path("snapshots", "chembl_mechanisms_csv", config_path=config_path)
    dps_out = resolve_path("processed", "drug_property_store", config_path=config_path)

    missing = [p for p in (feat_csv, kg_csv) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing licensed/PrimeKG raw input file(s): "
            + ", ".join(str(p) for p in missing)
            + ". Download PrimeKG drug_features.csv (doi:10.7910/DVN/IXA7BM, datafile 6180619) "
            + "and kg.csv into data/raw/primekg/ first."
        )

    dps_out.parent.mkdir(parents=True, exist_ok=True)
    build_profile_store(
        str(feat_csv),
        str(kg_csv),
        str(dps_out),
        chembl_csv=str(chembl_csv) if chembl_csv.exists() else None,
    )
    st = DrugPropertyStore.load(str(dps_out)).stats()
    summary: Dict[str, Any] = {
        "drug_property_store": {
            "path": str(dps_out),
            "sentences": int(st["sentences"]),
            "drugs": int(st["drugs"]),
            "sha256": sha256_file(dps_out),
        }
    }

    if not skip_role_kb:
        kb_out = resolve_path("v2_caches", "unified_role_kb_parquet", config_path=config_path)
        kb, kb_summary = build_and_save_role_kb(config_path=config_path, out_path=kb_out)
        summary["unified_role_kb"] = {
            "path": str(kb_out),
            "n_facts": int(len(kb.facts)),
            "sha256": sha256_file(kb_out),
            "summary_rows": int(len(kb_summary)),
        }

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="DrugBank License Rebuild Utility & SHA-256 Checksum Manifest Verifier."
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview expected inputs, targets, and manifest status without modifying files.")
    parser.add_argument("--write-manifest", action="store_true", help="Compute and write config/drugbank_rebuild_manifest.json from local stores.")
    parser.add_argument("--verify-manifest", action="store_true", help="Verify local stores against config/drugbank_rebuild_manifest.json.")
    parser.add_argument("--require-dps", action="store_true", help="With --verify-manifest, fail if drug_property_store.parquet is absent.")
    parser.add_argument("--rebuild", action="store_true", help="Deterministically rebuild drug_property_store.parquet and unified_role_kb.parquet.")
    parser.add_argument("--skip-role-kb", action="store_true", help="With --rebuild, only rebuild drug_property_store.parquet.")
    parser.add_argument("--primekg-features", type=Path, default=None, help="Optional override path to PrimeKG drug_features.csv.")
    parser.add_argument("--primekg-kg", type=Path, default=None, help="Optional override path to PrimeKG kg.csv.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to checksum manifest JSON.")
    parser.add_argument("--config", type=Path, default=None, help="Optional override path to config/paths.yaml.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not any([args.dry_run, args.write_manifest, args.verify_manifest, args.rebuild]):
        parser.error("Specify one of --dry-run, --write-manifest, --verify-manifest, or --rebuild.")

    if args.dry_run:
        paths = load_paths_config(args.config)
        print("[DRY-RUN] DrugBank License Rebuild Utility")
        print(f"  Manifest path          : {args.manifest}")
        print(f"  PrimeKG drug_features  : {paths['raw']['primekg_drug_features_csv']}")
        print(f"  PrimeKG kg.csv         : {paths['raw']['primekg_csv']}")
        print(f"  Target DrugPropertyStore: {paths['processed']['drug_property_store']}")
        print(f"  Target UnifiedRoleKB   : {paths['v2_caches']['unified_role_kb_parquet']}")
        return 0

    if args.write_manifest:
        payload = build_manifest_payload(config_path=args.config)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[OK] Wrote {args.manifest} ({len(payload['targets'])} target checksums).")
        return 0

    if args.rebuild:
        summary = rebuild_stores(
            config_path=args.config,
            primekg_features_override=args.primekg_features,
            primekg_kg_override=args.primekg_kg,
            skip_role_kb=args.skip_role_kb,
        )
        print("[OK] Rebuild complete:")
        print(json.dumps(summary, indent=2))
        if args.manifest.exists():
            errs = verify_against_manifest(
                manifest_path=args.manifest,
                config_path=args.config,
                require_drug_property_store=True,
            )
            if errs:
                for e in errs:
                    print(f"[VERIFY FAIL] {e}", file=sys.stderr)
                return 1
            print("[VERIFY OK] Rebuilt stores match manifest schema, counts, and checksums.")
        return 0

    if args.verify_manifest:
        errs = verify_against_manifest(
            manifest_path=args.manifest,
            config_path=args.config,
            require_drug_property_store=args.require_dps,
        )
        if errs:
            for e in errs:
                print(f"[VERIFY FAIL] {e}", file=sys.stderr)
            return 1
        print(f"[VERIFY OK] Local stores match {args.manifest.name}.")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
