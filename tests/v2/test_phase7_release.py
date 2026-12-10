"""Offline unit & integration tests for Phase 7C Public Release & JBI Submission Package."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v2.export_public_release import (
    DEFAULT_RELEASE_DIR,
    discover_runtime_src_files,
    text_contains_drugbank_prose,
    verify_public_release,
)
from scripts.v2.rebuild_drugbank_stores import (
    DEFAULT_MANIFEST_PATH,
    verify_against_manifest,
)

# ---------------------------------------------------------------------------
# Pure Unit Tests: Scrub Gate & DrugBank Prose Detection
# ---------------------------------------------------------------------------


def test_drugbank_shingle_detector_catches_exact_prose_and_allows_clean_text() -> None:
    sample_shingles = {
        "compoundx selectively inhibits hypothetical enzyme omega through reversible active site"
    }
    dirty = (
        "Evidence quote: CompoundX selectively inhibits hypothetical enzyme omega "
        "through reversible active site binding in microsomes."
    )
    clean = "[FDA-CYP] CompoundX is a strong inhibitor of CYP3A."
    assert text_contains_drugbank_prose(dirty, sample_shingles, k=10) is not None
    assert text_contains_drugbank_prose(clean, sample_shingles, k=10) is None


def test_verify_public_release_catches_secrets_paths_legacy_genai_and_drugbank(tmp_path: Path) -> None:
    """Synthetic clean-room verifier must hard-fail on every prohibited artifact class."""
    # Build tiny synthetic DrugPropertyStore parquet for deterministic offline test
    dps_path = tmp_path / "mini_dps.parquet"
    pd.DataFrame(
        [
            {
                "field": "mechanism_of_action",
                "sentence": (
                    "DrugAlpha selectively inhibits hepatic cytochrome enzyme alpha "
                    "through covalent binding to the active heme pocket."
                ),
            }
        ]
    ).to_parquet(dps_path, index=False)

    rel = tmp_path / "release_tree"
    rel.mkdir()
    # Populate minimum required files cleanly first
    required = [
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
    ]
    for r in required:
        p = rel / r
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix in {".pdf", ".png"}:
            p.write_bytes(b"%PDF-1.4\n")
        else:
            p.write_text("clean content\n", encoding="utf-8")

    # Clean tree passes with 0 violations
    ok_rep = verify_public_release(rel, dps_path=dps_path)
    assert ok_rep.passed, f"Unexpected violations on clean synthetic tree: {ok_rep.violations}"

    # Inject 7 distinct prohibited leak classes (constructed dynamically to avoid static secret literals)
    fake_oai = "sk-" + "proj-" + "1234567890abcdefghijklmnop"
    fake_goog = "AIza" + "SyD1234567890abcdefghijklmnopqrstuv"
    (rel / ".env").write_text(f"OPENAI_API_KEY={fake_oai}\n", encoding="utf-8")
    (rel / "_legacy").mkdir()
    (rel / "_legacy" / "old.txt").write_text("stale\n", encoding="utf-8")
    (rel / "internal_DO_NOT_SEND").mkdir()
    (rel / "internal_DO_NOT_SEND" / "key.csv").write_text("id\n1\n", encoding="utf-8")
    (rel / "leak_secret.py").write_text(f'KEY = "{fake_goog}"\n', encoding="utf-8")
    (rel / "leak_path.py").write_text('P = r"C:\\Users\\alice\\secret\\file.txt"\n', encoding="utf-8")
    (rel / "leak_genai.md").write_text("Declaration of generative AI in the writing process.\n", encoding="utf-8")
    (rel / "leak_drugbank.csv").write_text(
        "id,quote\n1,DrugAlpha selectively inhibits hepatic cytochrome enzyme alpha through covalent binding to the active heme pocket.\n",
        encoding="utf-8",
    )

    bad_rep = verify_public_release(rel, dps_path=dps_path)
    assert not bad_rep.passed
    joined = "\n".join(bad_rep.violations)
    assert "[FORBIDDEN_FILE] .env" in joined
    assert "[FORBIDDEN_PATH] _legacy" in joined
    assert "[FORBIDDEN_PATH] internal_DO_NOT_SEND" in joined
    assert "[SECRET:google_key] leak_secret.py" in joined
    assert "[LOCAL_PATH:windows_user_path] leak_path.py" in joined
    assert "[INTERNAL_OR_GENAI:genai_declaration] leak_genai.md" in joined
    assert "[DRUGBANK_PROSE] leak_drugbank.csv" in joined


def test_runtime_src_closure_has_zero_legacy_imports() -> None:
    files = discover_runtime_src_files(ROOT)
    assert len(files) >= 20
    rel_paths = [f.relative_to(ROOT).as_posix() for f in files]
    assert all(p.startswith("src/") for p in rel_paths)
    assert all("_legacy" not in p for p in rel_paths)
    assert "src/v2/benchmark.py" in rel_paths
    assert "src/adjudication/v2_rules.py" in rel_paths


# ---------------------------------------------------------------------------
# DrugBank Rebuild Manifest Integrity
# ---------------------------------------------------------------------------


def test_drugbank_rebuild_manifest_exists_and_verifies() -> None:
    assert DEFAULT_MANIFEST_PATH.exists(), f"Missing manifest: {DEFAULT_MANIFEST_PATH}"
    data = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0.0"
    assert "drug_property_store_parquet" in data["targets"]
    assert "unified_role_kb_parquet" in data["targets"]
    assert int(data["targets"]["drug_property_store_parquet"]["n_rows"]) == 51408
    assert int(data["targets"]["unified_role_kb_parquet"]["n_rows"]) == 21945

    errs = verify_against_manifest(DEFAULT_MANIFEST_PATH, require_drug_property_store=False)
    assert errs == [], f"Manifest verification failed: {errs}"


# ---------------------------------------------------------------------------
# JBI Submission Package Verification (Private Working Repo)
# ---------------------------------------------------------------------------


def test_jbi_highlights_strictly_under_85_chars_and_clean() -> None:
    jbi_dir = ROOT / "cse499b" / "jbi-submission"
    if not jbi_dir.exists():
        pytest.skip("JBI submission folder is excluded in the public code release.")

    hl_path = jbi_dir / "highlights.txt"
    assert hl_path.exists(), f"Missing JBI highlights: {hl_path}"
    lines = [ln.strip() for ln in hl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert 3 <= len(lines) <= 5, f"Expected 3-5 highlights bullets, got {len(lines)}"
    for i, bullet in enumerate(lines, 1):
        assert len(bullet) <= 85, (
            f"Highlight bullet #{i} exceeds Elsevier 85-char limit ({len(bullet)} chars): {bullet!r}"
        )
        assert not re.search(r"generative\s+ai|ai-assisted", bullet, re.IGNORECASE)


def test_jbi_submission_package_completeness_and_cleanliness() -> None:
    jbi_dir = ROOT / "cse499b" / "jbi-submission"
    if not jbi_dir.exists():
        pytest.skip("JBI submission folder is excluded in the public code release.")

    for fname in (
        "highlights.txt",
        "cover_letter.md",
        "TRIPOD_LLM_and_CHART_checklist.md",
        "graphical_abstract.png",
        "graphical_abstract.pdf",
        "main.pdf",
        "supplement.pdf",
    ):
        p = jbi_dir / fname
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty JBI artifact: {p}"

    for md_name in ("cover_letter.md", "TRIPOD_LLM_and_CHART_checklist.md"):
        txt = (jbi_dir / md_name).read_text(encoding="utf-8")
        assert not re.search(r"declaration\s+of\s+generative\s+ai|ai-assisted\s+technologies", txt, re.IGNORECASE)
        assert "TODO" not in txt and "TBD" not in txt


def test_clean_room_release_directory_passes_scrub_gate_if_present() -> None:
    if not DEFAULT_RELEASE_DIR.exists():
        pytest.skip("Clean-room release directory not present in this checkout.")
    dps = ROOT / "data" / "processed" / "drug_property_store.parquet"
    if not dps.exists():
        pytest.skip("Local DrugPropertyStore not available for cross-check.")
    rep = verify_public_release(DEFAULT_RELEASE_DIR, dps_path=dps, allow_git_dir=True)
    assert rep.passed, "Clean-room release scrub gate failed:\n" + "\n".join(rep.violations)
