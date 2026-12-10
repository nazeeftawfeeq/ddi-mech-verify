"""Shared best-effort JSON parsing for the atomic pipeline's stage modules.

Same repair strategy as src/extraction/extract.py's parse_json_triples (strip
markdown fences, find the outermost bracket pair) generalized to both object
{...} and list [...] shapes, since every stage here (0b/1/2/5 return a JSON
object, 0b/3/4 return a JSON list) needs identical repair logic -- kept as one
shared helper rather than duplicated six times.
"""

import json
import re


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"^```(json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def parse_json_object(raw: str) -> dict | None:
    """Best-effort parse of a single JSON object. Returns None if unparseable."""
    if not raw:
        return None
    text = _strip_fences(raw)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_json_list(raw: str) -> list | None:
    """Best-effort parse of a single JSON list. Returns None if unparseable,
    [] if the list is validly empty."""
    if not raw:
        return None
    text = _strip_fences(raw)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, list) else None
