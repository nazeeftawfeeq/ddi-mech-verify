"""Unified 459-claim drug-disjoint benchmark loader and evaluator (v2).

Reads only immutable gold annotations (`data/gold/`) and committed snapshot/key tables
declared in `config/paths.yaml`. Never modifies any gold file and holds no module-level
mutable global state.

Benchmark composition (180 drug pairs, 342 unique DrugBank drug IDs, zero dev/test overlap):
  - Dev (`n = 209`, 120 pairs, 227 drugs):
      Phase D expert-annotated claims (`124` TRUE / `32` FALSE / `53` UNCERTAIN+NOT_CHECKABLE),
      with exact inverse-probability Horvitz-Thompson design weights (`native_weight`).
  - Test — Random (`n = 120`, 60 unseen pairs, 115 drugs):
      Pure uniform random draw from the 2,307-claim Test pool (`80` TRUE / `13` FALSE / `27` Other).
  - Test — Flagged (`n = 30`, same 60 pairs):
      Claims flagged wrong by >=1 system (`12` TRUE / `15` FALSE / `3` Other).
      Used for contradiction precision and pooled false-claim audit only (not probability-sampled).
  - Test — Enriched (`n = 100`, same 60 pairs):
      Stratified false-enriched draw (`60` S1 suspected + `40` S2 rest; `37` TRUE / `22` FALSE / `41` Other),
      with exact Horvitz-Thompson stratum weights (`S1 = 296/60`, `S2 = 1836/40`).
  - Test — Combined Weighted (`n = 220` = Random + Enriched, `35` FALSE):
      Combined probability-sampled Test view with exact two-phase Horvitz-Thompson weights
      (`combined_test_weight = 1 / [pi_1 + (1 - pi_1) * pi_{2|s}]`).
  - Test — Full (`n = 250` = Random + Flagged + Enriched, `50` FALSE).
  - 5-Fold Drug-Disjoint CV (`n = 429` probability-sampled items = Dev 209 + Test 220, `67` FALSE):
      Connected components of the 180-pair drug graph are stratified into 5 balanced folds with
      strictly zero DrugBank drug ID overlap between train and test in every fold.
  - Adversarial Exam (`n = 126` falsified perturbed items; `223` total rows in `judge_exam_labels_v1.csv`).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.v2.paths import load_paths_config, project_root

VALID_LABELS = frozenset({"TRUE", "FALSE", "UNCERTAIN", "NOT_CHECKABLE"})
DECIDED_LABELS = frozenset({"TRUE", "FALSE"})

CLAIM_TYPE_MAP: dict[str, str] = {
    "drug_target": "single_drug",
    "pd_effect": "single_drug",
    "class_membership": "single_drug",
    "background_fact": "single_drug",
    "substrate_of": "metabolism_transport",
    "drug_enzyme_action": "metabolism_transport",
    "elimination": "metabolism_transport",
    "pair_interaction": "pair_interaction",
    "exposure_change": "pair_interaction",
    "unknown": "not_framed",
}

_PHASE_D_LOST_ITEMS = frozenset({"A072"})
_PHASE_D_GEN_MAP = {"G": "gpt-4o-mini", "D": "deepseek-v4-flash"}
_CLOSED_BOOK_PREFIX = "B2|openrouter:xiaomi/mimo-v2.6-flash|"
_NEG_VERDICTS = frozenset({"CONTRADICTED", "CONFLICTING"})
_ROLE_WARNING = "CONTRADICTION_ROLE_NOT_EXCLUSIVE"


def _norm_label(value: Any) -> str:
    """Normalize Excel boolean/text gold labels without mutating the source file."""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip().upper().replace(" ", "_")


def _resolve(cfg: dict[str, Any], section: str, key: str, root: Path) -> Path:
    rel = Path(cfg[section][key])
    return rel if rel.is_absolute() else root / rel


def _map_claim_type(assertion_kind: Any) -> str:
    if assertion_kind is None or (isinstance(assertion_kind, float) and math.isnan(assertion_kind)):
        return "not_framed"
    return CLAIM_TYPE_MAP.get(str(assertion_kind).strip(), "not_framed")


def wilson_ci(k: float, n: float, z: float = 1.96) -> tuple[float | None, float | None, float | None]:
    """Return `(proportion, ci_low, ci_high)` using the Wilson score interval."""
    if n <= 0:
        return (None, None, None)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + (z * z) / (4.0 * n * n))) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


@dataclass(frozen=True)
class CVFold:
    """One strictly drug-disjoint cross-validation fold."""

    fold_index: int
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    train_drugs: frozenset[str]
    test_drugs: frozenset[str]


@dataclass(frozen=True)
class UnifiedBenchmark:
    """Immutable container for the unified 459-claim benchmark and splits."""

    all_claims: pd.DataFrame
    dev_pairs: pd.DataFrame
    test_pairs: pd.DataFrame
    test_pool_size: int
    test_s1_size: int
    test_s2_size: int

    @property
    def dev(self) -> pd.DataFrame:
        return self.all_claims[self.all_claims["split"] == "dev"].reset_index(drop=True)

    @property
    def test_random(self) -> pd.DataFrame:
        return self.all_claims[self.all_claims["split"] == "test_random"].reset_index(drop=True)

    @property
    def test_flagged(self) -> pd.DataFrame:
        return self.all_claims[self.all_claims["split"] == "test_flagged"].reset_index(drop=True)

    @property
    def test_enriched(self) -> pd.DataFrame:
        return self.all_claims[self.all_claims["split"] == "test_enriched"].reset_index(drop=True)

    @property
    def test_weighted(self) -> pd.DataFrame:
        mask = self.all_claims["split"].isin(["test_random", "test_enriched"])
        return self.all_claims[mask].reset_index(drop=True)

    @property
    def test_full(self) -> pd.DataFrame:
        return self.all_claims[self.all_claims["super_split"] == "test"].reset_index(drop=True)

    @property
    def probability_sampled(self) -> pd.DataFrame:
        return self.all_claims[self.all_claims["is_probability_sampled"]].reset_index(drop=True)

    @property
    def dev_drug_ids(self) -> frozenset[str]:
        return frozenset(set(self.dev_pairs["id_a"]) | set(self.dev_pairs["id_b"]))

    @property
    def test_drug_ids(self) -> frozenset[str]:
        return frozenset(set(self.test_pairs["id_a"]) | set(self.test_pairs["id_b"]))

    def assert_no_test_drug_leakage(self, drug_ids: Iterable[str]) -> None:
        """Raise ValueError if any DrugBank ID in `drug_ids` belongs to the held-out Test set."""
        overlap = set(drug_ids) & set(self.test_drug_ids)
        if overlap:
            sample = sorted(overlap)[:10]
            raise ValueError(
                f"Test drug leakage detected: {len(overlap)} held-out Test drugs present "
                f"(sample: {sample})"
            )

    def cv_folds(self, n_folds: int = 5) -> list[CVFold]:
        """Build `n_folds` strictly drug-disjoint CV folds over the 429 probability-sampled claims.

        Connected components of the 180-pair drug graph are assigned atomically using
        deterministic greedy balancing on `(false_count, total_count)` so every fold has
        comparable size and FALSE-claim balance with zero shared drugs across train and test.
        """
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")

        df = self.probability_sampled.copy()
        all_pairs = pd.concat(
            [self.dev_pairs[["pair_id", "id_a", "id_b"]], self.test_pairs[["pair_id", "id_a", "id_b"]]],
            ignore_index=True,
        )

        # Build connected components over DrugBank drug IDs across all 180 pairs.
        adj: dict[str, set[str]] = defaultdict(set)
        for row in all_pairs.itertuples(index=False):
            adj[row.id_a].add(row.id_b)
            adj[row.id_b].add(row.id_a)

        visited: set[str] = set()
        drug_to_comp: dict[str, int] = {}
        comp_id = 0
        for drug in sorted(adj):
            if drug in visited:
                continue
            stack = [drug]
            while stack:
                u = stack.pop()
                if u in visited:
                    continue
                visited.add(u)
                drug_to_comp[u] = comp_id
                stack.extend(sorted(adj[u] - visited))
            comp_id += 1

        df["component_id"] = df["drug_a_id"].map(drug_to_comp)
        if df["component_id"].isna().any():
            raise ValueError("Failed to map some claims to a drug-graph connected component")

        # Summarize each component by (n_false, n_claims, comp_id) and pack deterministically.
        comp_stats: list[tuple[int, int, int]] = []
        for cid, grp in df.groupby("component_id", sort=True):
            n_false = int((grp["label"] == "FALSE").sum())
            comp_stats.append((n_false, len(grp), int(cid)))
        # Largest FALSE count first, then largest total claim count, then deterministic cid tiebreak.
        comp_stats.sort(key=lambda x: (-x[0], -x[1], x[2]))

        fold_false = [0] * n_folds
        fold_total = [0] * n_folds
        comp_to_fold: dict[int, int] = {}
        for n_false, n_total, cid in comp_stats:
            # Prefer fold with fewest FALSE claims if this component has FALSE claims, else smallest total.
            if n_false > 0:
                target = min(range(n_folds), key=lambda f: (fold_false[f], fold_total[f], f))
            else:
                target = min(range(n_folds), key=lambda f: (fold_total[f], fold_false[f], f))
            comp_to_fold[cid] = target
            fold_false[target] += n_false
            fold_total[target] += n_total

        df["cv_fold"] = df["component_id"].map(comp_to_fold)
        folds: list[CVFold] = []
        for f in range(n_folds):
            test_f = df[df["cv_fold"] == f].drop(columns=["component_id"]).reset_index(drop=True)
            train_f = df[df["cv_fold"] != f].drop(columns=["component_id"]).reset_index(drop=True)
            train_drugs = frozenset(set(train_f["drug_a_id"]) | set(train_f["drug_b_id"]))
            test_drugs = frozenset(set(test_f["drug_a_id"]) | set(test_f["drug_b_id"]))
            if train_drugs & test_drugs:
                raise AssertionError(f"Fold {f} violated drug disjointness!")
            folds.append(
                CVFold(
                    fold_index=f,
                    train_df=train_f,
                    test_df=test_f,
                    train_drugs=train_drugs,
                    test_drugs=test_drugs,
                )
            )
        return folds


def _load_dev_split(cfg: dict[str, Any], root: Path, dev_pairs: pd.DataFrame) -> pd.DataFrame:
    """Load the 209-claim Dev split (Phase D Task A) with exact inverse-probability weights."""
    gold_xlsx = _resolve(cfg, "gold", "phase_d_expert_xlsx", root)
    key_csv = _resolve(cfg, "benchmark", "phase_d_key_csv", root)
    triples_csv = _resolve(cfg, "benchmark", "phase_d_triples_csv", root)
    asrun_csv = _resolve(cfg, "benchmark", "phase_d_claims_asrun_csv", root)
    final_csv = _resolve(cfg, "benchmark", "phase_d_claims_final_csv", root)
    guard_csv = _resolve(cfg, "benchmark", "phase_d_guard_changes_csv", root)

    g = pd.read_excel(gold_xlsx, sheet_name="A_claims")
    g["label"] = g["label"].map(_norm_label)
    k = pd.read_csv(key_csv)
    merged = k.merge(g[["item_id", "label"]], on="item_id", how="left")
    merged["label"] = merged["label"].fillna("")

    missing_ids = set(merged.loc[merged["label"] == "", "item_id"])
    if not (missing_ids <= _PHASE_D_LOST_ITEMS):
        raise ValueError(f"Unexpected unlabelled Phase D items: {sorted(missing_ids - _PHASE_D_LOST_ITEMS)}")
    merged = merged[merged["label"] != ""].copy()

    # Explode pipe-delimited claim_ids (one item merged 2 duplicate claims -> 209 unique claim_ids).
    rows: list[dict[str, Any]] = []
    for r in merged.itertuples(index=False):
        cids = str(r.claim_ids).split("|")
        verdicts = str(r.verdicts).split("|")
        pools = str(r.pools).split("|")
        strata = str(r.strata).split("|")
        gens = str(r.generators).split("|")
        for cid, v, pool, strat, gen in zip(cids, verdicts, pools, strata, gens):
            rows.append(
                {
                    "item_id": r.item_id,
                    "claim_id": cid,
                    "claim_text_kit": str(r.text),
                    "asrun_verdict": v,
                    "pool": pool,
                    "stratum": strat,
                    "generator": gen,
                    "label": r.label,
                }
            )
    c = pd.DataFrame(rows)

    # Exact Phase D inverse-probability design weights (mirrors expert_analysis_phase_d.weights).
    full = pd.read_csv(asrun_csv)
    pair_stratum = dev_pairs.set_index("pair_id")["stratum"]
    full["pair_id"] = full["doc_id"].str.split("-").str[0]
    full["stratum"] = full["pair_id"].map(pair_stratum)
    full["generator"] = full["doc_id"].str.split("-").str[1].map(_PHASE_D_GEN_MAP)
    full["flags"] = full["flags"].fillna("")
    guard_ids = set(pd.read_csv(guard_csv)["claim_id"])
    census = (
        full["verdict"].isin(["CONTRADICTED", "CONFLICTING"])
        | full["flags"].str.contains("SECOND_CHECK_OVERRULED")
        | full["claim_id"].isin(guard_ids)
    )
    cell_size = full[~census].groupby(["verdict", "stratum", "generator"]).size()
    quota = c[c["pool"].str.startswith("quota_")]
    drawn = quota.groupby(["asrun_verdict", "stratum", "generator"])["claim_id"].nunique()

    native_weights: list[float] = []
    for r in c.itertuples(index=False):
        if r.pool.startswith("quota_"):
            key = (r.asrun_verdict, r.stratum, r.generator)
            native_weights.append(float(cell_size[key] / drawn[key]))
        else:
            native_weights.append(1.0)
    c["native_weight"] = native_weights
    c = c.drop_duplicates("claim_id").reset_index(drop=True)

    # Join structured triple metadata, DrugBank pair IDs, and assertion_kind.
    triples = pd.read_csv(triples_csv)
    if "arm" in triples.columns:
        triples = triples[triples["arm"] == "B"].copy()
    triples["claim_id"] = triples["doc_id"].astype(str) + ":" + triples["triple_index"].astype(str)
    triples = triples.drop_duplicates("claim_id")

    final_claims = pd.read_csv(final_csv, usecols=["claim_id", "assertion_kind"]).drop_duplicates("claim_id")
    pair_meta = dev_pairs[["pair_id", "id_a", "id_b", "drug_a", "drug_b"]].drop_duplicates("pair_id")

    df = c.merge(
        triples[["claim_id", "doc_id", "pair_id", "subject", "relation", "object", "subject_id", "object_id"]],
        on="claim_id",
        how="left",
    )
    df = df.merge(final_claims, on="claim_id", how="left")
    df = df.merge(pair_meta, on="pair_id", how="left")

    df["split"] = "dev"
    df["super_split"] = "dev"
    df["claim_text"] = df["claim_text_kit"]
    df["claim_type"] = df["assertion_kind"].map(_map_claim_type)
    df["extraction_faithful"] = ""
    df["combined_test_weight"] = np.nan
    df["design_stratum"] = df["pool"]
    df["is_probability_sampled"] = True
    df = df.rename(columns={"id_a": "drug_a_id", "id_b": "drug_b_id"})

    return _standardize_columns(df)


def _compute_test_pool_strata(
    cfg: dict[str, Any],
    root: Path,
    r2_key: pd.DataFrame,
) -> tuple[int, int, int, dict[str, str]]:
    """Compute exact Test pool size `N_U`, Round-3 strata sizes (`N_S1`, `N_S2`), and S1/S2 map
    for Round-2 Part A items so combined Test weights are exact Horvitz-Thompson weights.
    """
    r2_claims = pd.read_csv(_resolve(cfg, "benchmark", "round2_claims_csv", root))
    cache_path = _resolve(cfg, "benchmark", "baseline_holistic_cache_jsonl", root)

    # Build claim_id -> (mimo_verdict, closed_verdict) from cached holistic/closed-book runs.
    mimo_prefix = "B1|openrouter:xiaomi/mimo-v2.6-flash|"
    mimo_map: dict[str, str] = {}
    closed_map: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            key = rec.get("key", "")
            if "|r2:" not in key:
                continue
            cid = key.rsplit("|r2:", 1)[1]
            verdict = str(rec.get("answer", {}).get("verdict", "")).lower()
            if key.startswith(mimo_prefix):
                mimo_map[cid] = verdict
            elif key.startswith(_CLOSED_BOOK_PREFIX):
                closed_map[cid] = verdict

    # Unique claim texts in the 2,307-claim Test pool (matches build_expert_kit_round2/3).
    parts = r2_claims[["subject", "relation", "object"]].fillna("").astype(str)
    r2_claims["text_key"] = (
        parts["subject"].str.strip() + " " + parts["relation"].str.strip() + " " + parts["object"].str.strip()
    ).str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
    n_pool_total = int(r2_claims["text_key"].nunique())

    # Determine S1 vs S2 membership for each Round-2 Part A item using identical signals as Round 3.
    r2_claims["flags"] = r2_claims["flags"].fillna("")
    r2_idx = r2_claims.set_index("claim_id")
    part_a_stratum: dict[str, str] = {}
    for r in r2_key[r2_key["part"] == "A"].itertuples(index=False):
        cids = str(r.claim_ids).split("|")
        is_s1 = False
        for cid in cids:
            if cid in r2_idx.index:
                verdict = str(r2_idx.loc[cid, "verdict"])
                flags = str(r2_idx.loc[cid, "flags"])
                if verdict in _NEG_VERDICTS or _ROLE_WARNING in flags:
                    is_s1 = True
            if mimo_map.get(cid) == "contradicted" or closed_map.get(cid) == "false":
                is_s1 = True
        part_a_stratum[r.item_id] = "S1" if is_s1 else "S2"

    # Exact S1 / S2 stratum sizes from the Round-3 key table (296 and 1836).
    r3_key = pd.read_csv(_resolve(cfg, "benchmark", "round3_key_csv", root))
    s1_size = int(r3_key.loc[r3_key["design_stratum"] == "S1", "stratum_size"].iloc[0])
    s2_size = int(r3_key.loc[r3_key["design_stratum"] == "S2", "stratum_size"].iloc[0])
    return n_pool_total, s1_size, s2_size, part_a_stratum


def _load_test_splits(
    cfg: dict[str, Any],
    root: Path,
    test_pairs: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int, int]:
    """Load Test Random (120), Test Flagged (30), and Test Enriched (100) with exact weights."""
    r2_gold = pd.read_csv(_resolve(cfg, "gold", "round2_adjudicated_csv", root))
    r2_key = pd.read_csv(_resolve(cfg, "benchmark", "round2_key_csv", root))
    r3_gold = pd.read_csv(_resolve(cfg, "gold", "round3_adjudicated_csv", root))
    r3_key = pd.read_csv(_resolve(cfg, "benchmark", "round3_key_csv", root))
    triples = pd.read_csv(_resolve(cfg, "benchmark", "round2_triples_csv", root))
    r2_claims = pd.read_csv(
        _resolve(cfg, "benchmark", "round2_claims_csv", root),
        usecols=["claim_id", "assertion_kind"],
    ).drop_duplicates("claim_id")

    if "arm" in triples.columns:
        triples = triples[triples["arm"] == "B"].copy()
    triples["claim_id"] = triples["doc_id"].astype(str) + ":" + triples["triple_index"].astype(str)
    triples = triples.drop_duplicates("claim_id")

    n_pool_total, s1_size, s2_size, part_a_stratum = _compute_test_pool_strata(cfg, root, r2_key)

    # Exact two-phase Horvitz-Thompson combined inclusion probabilities for n=220 (Random + Enriched):
    #   pi_1       = 120 / N_pool_total
    #   pi_{2|S1}  = 60 / s1_size
    #   pi_{2|S2}  = 40 / s2_size
    #   pi_comb(s) = pi_1 + (1 - pi_1) * pi_{2|s}
    pi_1 = 120.0 / float(n_pool_total)
    pi_comb = {
        "S1": pi_1 + (1.0 - pi_1) * (60.0 / float(s1_size)),
        "S2": pi_1 + (1.0 - pi_1) * (40.0 / float(s2_size)),
    }

    # --- Round 2 (Part A = 120 random, Part B = 30 flagged) ---
    r2 = r2_key.merge(r2_gold[["item_id", "q1", "q2"]], on="item_id", how="inner")
    r2["claim_id"] = r2["q2_claim_id"]
    r2["label"] = r2["q1"].map(_norm_label)
    r2["extraction_faithful"] = r2["q2"].fillna("").astype(str).str.strip().str.upper()
    r2["split"] = np.where(r2["part"] == "A", "test_random", "test_flagged")
    r2["super_split"] = "test"
    r2["native_weight"] = np.where(r2["part"] == "A", 1.0, np.nan)
    r2["design_stratum"] = [
        part_a_stratum.get(r.item_id, "flagged") if r.part == "A" else "flagged"
        for r in r2.itertuples(index=False)
    ]
    r2["combined_test_weight"] = [
        1.0 / pi_comb[s] if s in pi_comb else np.nan for s in r2["design_stratum"]
    ]
    r2["is_probability_sampled"] = r2["part"] == "A"
    r2["claim_text"] = r2["text"].astype(str)

    # --- Round 3 (100 enriched: 60 S1 + 40 S2) ---
    r3 = r3_key.merge(r3_gold[["item_id", "q1", "q2"]], on="item_id", how="inner")
    r3["claim_id"] = r3["q2_claim_id"]
    r3["label"] = r3["q1"].map(_norm_label)
    r3["extraction_faithful"] = r3["q2"].fillna("").astype(str).str.strip().str.upper()
    r3["split"] = "test_enriched"
    r3["super_split"] = "test"
    r3["native_weight"] = r3["weight"].astype(float)
    r3["combined_test_weight"] = [1.0 / pi_comb[s] for s in r3["design_stratum"]]
    r3["is_probability_sampled"] = True
    r3["claim_text"] = r3["text"].astype(str)

    keep_cols = [
        "item_id",
        "claim_id",
        "split",
        "super_split",
        "claim_text",
        "label",
        "extraction_faithful",
        "native_weight",
        "combined_test_weight",
        "design_stratum",
        "is_probability_sampled",
    ]
    test_df = pd.concat([r2[keep_cols], r3[keep_cols]], ignore_index=True)

    pair_meta = test_pairs[["pair_id", "id_a", "id_b", "drug_a", "drug_b"]].drop_duplicates("pair_id")
    test_df = test_df.merge(
        triples[
            [
                "claim_id",
                "doc_id",
                "pair_id",
                "stratum",
                "generator",
                "subject",
                "relation",
                "object",
                "subject_id",
                "object_id",
            ]
        ],
        on="claim_id",
        how="left",
    )
    test_df = test_df.merge(r2_claims, on="claim_id", how="left")
    test_df = test_df.merge(pair_meta, on="pair_id", how="left")
    test_df["claim_type"] = test_df["assertion_kind"].map(_map_claim_type)
    test_df = test_df.rename(columns={"id_a": "drug_a_id", "id_b": "drug_b_id"})

    return _standardize_columns(test_df), n_pool_total, s1_size, s2_size


_STANDARD_COLUMNS = [
    "claim_id",
    "item_id",
    "split",
    "super_split",
    "pair_id",
    "doc_id",
    "drug_a",
    "drug_b",
    "drug_a_id",
    "drug_b_id",
    "stratum",
    "generator",
    "claim_text",
    "subject",
    "relation",
    "object",
    "subject_id",
    "object_id",
    "assertion_kind",
    "claim_type",
    "label",
    "extraction_faithful",
    "native_weight",
    "combined_test_weight",
    "design_stratum",
    "is_probability_sampled",
]


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df[_STANDARD_COLUMNS].copy()
    for col in ("subject", "relation", "object", "subject_id", "object_id", "assertion_kind", "extraction_faithful"):
        out[col] = out[col].fillna("").astype(str)
    return out


def _load_canonical_benchmark(cfg: dict[str, Any], root: Path) -> UnifiedBenchmark | None:
    """Load directly from standardized `data/benchmark/` CSVs if configured and present."""
    bench_cfg = cfg.get("benchmark", {})
    claims_rel = bench_cfg.get("canonical_claims_csv")
    pairs_rel = bench_cfg.get("canonical_pairs_csv")
    meta_rel = bench_cfg.get("canonical_metadata_json")
    if not (claims_rel and pairs_rel and meta_rel):
        return None
    claims_p = Path(claims_rel) if Path(claims_rel).is_absolute() else root / claims_rel
    pairs_p = Path(pairs_rel) if Path(pairs_rel).is_absolute() else root / pairs_rel
    meta_p = Path(meta_rel) if Path(meta_rel).is_absolute() else root / meta_rel
    if not (claims_p.exists() and pairs_p.exists() and meta_p.exists()):
        return None

    all_raw = pd.read_csv(claims_p)
    all_df = _standardize_columns(all_raw)
    all_df["is_probability_sampled"] = all_df["is_probability_sampled"].astype(bool)

    pairs_df = pd.read_csv(pairs_p)
    dev_pairs = pairs_df[pairs_df["split"] == "dev"].drop(columns=["split"]).reset_index(drop=True)
    test_pairs = pairs_df[pairs_df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    n_pool_total = int(meta["test_pool_size"])
    s1_size = int(meta["test_s1_size"])
    s2_size = int(meta["test_s2_size"])

    if len(all_df) != 459 or all_df["claim_id"].nunique() != 459:
        raise AssertionError(f"Invalid canonical benchmark claims count: {len(all_df)}")
    if not set(all_df["label"]).issubset(VALID_LABELS):
        raise AssertionError(f"Invalid labels found: {set(all_df['label']) - VALID_LABELS}")
    if (set(dev_pairs["id_a"]) | set(dev_pairs["id_b"])) & (set(test_pairs["id_a"]) | set(test_pairs["id_b"])):
        raise AssertionError("Dev/Test drug overlap detected in canonical benchmark")

    return UnifiedBenchmark(
        all_claims=all_df,
        dev_pairs=dev_pairs,
        test_pairs=test_pairs,
        test_pool_size=n_pool_total,
        test_s1_size=s1_size,
        test_s2_size=s2_size,
    )


def load_benchmark(config_path: Path | str | None = None) -> UnifiedBenchmark:
    """Load and verify the unified 459-claim benchmark across all 180 drug pairs."""
    root = project_root()
    cfg = load_paths_config(config_path)

    canonical = _load_canonical_benchmark(cfg, root)
    if canonical is not None:
        return canonical

    dev_pairs = pd.read_csv(_resolve(cfg, "benchmark", "phase_d_sample_csv", root))
    test_pairs = pd.read_csv(_resolve(cfg, "benchmark", "round2_sample_csv", root))

    dev_df = _load_dev_split(cfg, root, dev_pairs)
    test_df, n_pool_total, s1_size, s2_size = _load_test_splits(cfg, root, test_pairs)

    all_df = pd.concat([dev_df, test_df], ignore_index=True)

    # Hard integrity checks on counts, labels, uniqueness, and drug disjointness.
    if len(dev_df) != 209:
        raise AssertionError(f"Expected 209 Dev claims, got {len(dev_df)}")
    if len(test_df) != 250:
        raise AssertionError(f"Expected 250 Test claims, got {len(test_df)}")
    if len(all_df) != 459:
        raise AssertionError(f"Expected 459 total claims, got {len(all_df)}")
    if all_df["claim_id"].nunique() != 459:
        raise AssertionError("Duplicate claim_id found in unified benchmark")
    if not set(all_df["label"]).issubset(VALID_LABELS):
        raise AssertionError(f"Invalid labels found: {set(all_df['label']) - VALID_LABELS}")

    dev_drugs = set(dev_pairs["id_a"]) | set(dev_pairs["id_b"])
    test_drugs = set(test_pairs["id_a"]) | set(test_pairs["id_b"])
    if dev_drugs & test_drugs:
        raise AssertionError(f"Dev/Test drug overlap detected: {sorted(dev_drugs & test_drugs)}")

    return UnifiedBenchmark(
        all_claims=all_df,
        dev_pairs=dev_pairs,
        test_pairs=test_pairs,
        test_pool_size=n_pool_total,
        test_s1_size=s1_size,
        test_s2_size=s2_size,
    )


def load_adversarial_exam(
    perturbed_only: bool = True,
    config_path: Path | str | None = None,
) -> pd.DataFrame:
    """Load the adversarial exam labels (`126` falsified perturbed items by default, `223` total)."""
    root = project_root()
    cfg = load_paths_config(config_path)
    df = pd.read_csv(_resolve(cfg, "gold", "judge_exam_labels_csv", root))
    if perturbed_only:
        df = df[(df["section"] == "perturbed") & (df["label"] == "unsupported")].reset_index(drop=True)
        if len(df) != 126:
            raise AssertionError(f"Expected 126 falsified adversarial exam items, got {len(df)}")
    return df


def evaluate_predictions(
    df: pd.DataFrame,
    accepted_mask: pd.Series | np.ndarray,
    flagged_mask: pd.Series | np.ndarray | None = None,
    weight_col: str | None = None,
) -> dict[str, Any]:
    """Compute standardized v2 verification metrics on any benchmark slice.

    Returns coverage (overall + by claim type), precision vs. base rate (with 95% Wilson CIs),
    false-claim sensitivity (weighted and raw), false-flag rate on TRUE claims, and
    contradiction precision.
    """
    n = len(df)
    acc = np.asarray(accepted_mask, dtype=bool)
    flg = np.zeros(n, dtype=bool) if flagged_mask is None else np.asarray(flagged_mask, dtype=bool)
    if len(acc) != n or len(flg) != n:
        raise ValueError("Prediction masks must match dataframe length")

    if weight_col is None:
        w = np.ones(n, dtype=float)
    else:
        w = df[weight_col].to_numpy(dtype=float)
        if np.isnan(w).any():
            raise ValueError(f"NaN weights found in column {weight_col!r}")

    labels = df["label"].to_numpy()
    is_true = labels == "TRUE"
    is_false = labels == "FALSE"
    is_decided = is_true | is_false

    def _w_rate(num_mask: np.ndarray, den_mask: np.ndarray) -> tuple[float | None, float | None, float | None]:
        den_w = w[den_mask]
        if len(den_w) == 0 or den_w.sum() <= 0:
            return (None, None, None)
        p = float(w[num_mask & den_mask].sum() / den_w.sum())
        n_eff = float((den_w.sum() ** 2) / (den_w ** 2).sum())
        _, lo, hi = wilson_ci(p * n_eff, n_eff)
        return (p, lo, hi)

    cov, cov_lo, cov_hi = _w_rate(acc, np.ones(n, dtype=bool))
    prec, prec_lo, prec_hi = _w_rate(is_true, acc & is_decided)
    base_rate, _, _ = _w_rate(is_true, is_decided)
    sens, sens_lo, sens_hi = _w_rate(flg, is_false)
    ffr, ffr_lo, ffr_hi = _w_rate(flg, is_true)
    contra_prec, contra_lo, contra_hi = _w_rate(is_false, flg & is_decided)

    # Coverage breakdown by canonical claim type.
    cov_by_type: dict[str, float | None] = {}
    for ctype in ("single_drug", "metabolism_transport", "pair_interaction", "not_framed"):
        cmask = df["claim_type"].to_numpy() == ctype
        ct_cov, _, _ = _w_rate(acc, cmask)
        cov_by_type[f"coverage_{ctype}"] = ct_cov

    n_false = int(is_false.sum())
    n_true = int(is_true.sum())
    return {
        "n_claims": n,
        "n_true": n_true,
        "n_false": n_false,
        "n_decided": int(is_decided.sum()),
        "n_accepted": int(acc.sum()),
        "n_flagged": int(flg.sum()),
        "false_flagged_raw": int((flg & is_false).sum()),
        "false_accepted_raw": int((acc & is_false).sum()),
        "true_flagged_raw": int((flg & is_true).sum()),
        "coverage": cov,
        "coverage_ci_low": cov_lo,
        "coverage_ci_high": cov_hi,
        "precision": prec,
        "precision_ci_low": prec_lo,
        "precision_ci_high": prec_hi,
        "base_rate": base_rate,
        "precision_over_base": None if (prec is None or base_rate is None) else prec - base_rate,
        "false_sensitivity": sens,
        "false_sensitivity_ci_low": sens_lo,
        "false_sensitivity_ci_high": sens_hi,
        "false_sensitivity_raw": (float((flg & is_false).sum() / n_false) if n_false else None),
        "false_flag_rate": ffr,
        "false_flag_rate_ci_low": ffr_lo,
        "false_flag_rate_ci_high": ffr_hi,
        "contradiction_precision": contra_prec,
        "contradiction_precision_ci_low": contra_lo,
        "contradiction_precision_ci_high": contra_hi,
        **cov_by_type,
    }
