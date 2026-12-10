"""Centralized path resolution from config/paths.yaml (zero hardcoded script paths)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent.parent


def load_paths_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load config/paths.yaml as a raw dictionary."""
    cfg = Path(config_path) if config_path is not None else project_root() / "config" / "paths.yaml"
    with cfg.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_path(section: str, key: str, config_path: Path | str | None = None) -> Path:
    """Resolve a single path entry under `section.key` relative to the repo root."""
    cfg = load_paths_config(config_path)
    rel = cfg[section][key]
    p = Path(rel)
    return p if p.is_absolute() else project_root() / p
