"""Neuro-Symbolic Claim-Frame Parser (Phase 4, v2).

Parses atomic pharmacological claims into typed `ParsedClaimFrame` structures supporting both:
  - Task 5 (Compositional Mechanistic Verification): pair PK exposure-direction claims (with
    active/passive voice and clearance/metabolism polarity inversion) and pair PD claims.
  - Task 6 (Neuro-Symbolic Role-Consistency Verification): single-drug PK and PD role assertions
    with potency, exclusivity, modality, and polarity.

Provides three clean, zero-global-state parser modes for controlled ablation:
  1. `rule_parser` (`$0.00`, 100% deterministic): regex + `normalisation.py` + `role_kb` grounding.
  2. `neural_parser` (`gpt-4o-mini`, `temperature=0.0`, `frame_parse_v1`): zero-evidence claim-only
     JSON extraction followed by strict deterministic DrugBank ID & target grounding, backed by an
     append-only JSONL cache (`phase4_claim_frames_cache.jsonl`) that never caches failures and
     enforces a hard `estimate_only=True` zero-API-call guard.
  3. `hybrid_parser`: deterministic `rule_parser` first; preserves deterministic PK single-drug
     slots and delegates unparsed/PD/complex pair slots to grounded `neural_parser`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from src.adjudication.label_store import DrugBankNames, norm as norm_drug_name, strip_salt
from src.adjudication.normalisation import FAMILY as NORM_FAMILY
from src.adjudication.normalisation import SPECIFIC as NORM_SPECIFIC
from src.adjudication.normalisation import resolve as resolve_pk_mention
from src.extraction.atomic.json_utils import parse_json_object
from src.v2.role_kb import UnifiedRoleKB, normalize_pd_phrase

PARSER_MODEL = "gpt-4o-mini"
PARSER_PROMPT_VERSION = "frame_parse_v1"
GPT4O_MINI_PRICE_IN_PER_1M = 0.15
GPT4O_MINI_PRICE_OUT_PER_1M = 0.60

# Approximate token counts for `--estimate-only` (conservative upper bound for short JSON calls).
EST_SYSTEM_TOKENS = 275
EST_OUTPUT_TOKENS = 95

PK_FAMILIES: frozenset[str] = frozenset(
    {"CYP", "P-gp", "BCRP", "OATP", "OAT", "OCT", "MATE", "UGT", "BSEP"}
)

VALID_FRAME_KINDS: frozenset[str] = frozenset({"single_drug_role", "pair_pk", "pair_pd", "unparsed"})
VALID_POLARITIES: frozenset[str] = frozenset({"affirmed", "negated"})
VALID_MODALITIES: frozenset[str] = frozenset({"asserted", "hedged"})
VALID_ROLES: frozenset[str] = frozenset(
    {
        "inhibitor",
        "inducer",
        "substrate",
        "antagonist",
        "blocker",
        "agonist",
        "activator",
        "opener",
        "modulator",
        "binder",
        "",
    }
)
VALID_POTENCIES: frozenset[str] = frozenset({"strong", "moderate", "weak", ""})
VALID_DIRECTIONS: frozenset[str] = frozenset({"increases", "decreases", "alters", ""})
VALID_PD_RELATIONS: frozenset[str] = frozenset(
    {"additive_overlapping", "antagonistic_counteractive", "generic_pd", ""}
)

_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Input & Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimInput:
    """Normalized claim input record accepted by all Phase 4 parsers."""

    claim_id: str
    claim_text: str
    drug_a: str = ""
    drug_a_id: str = ""
    drug_b: str = ""
    drug_b_id: str = ""
    subject: str = ""
    relation: str = ""
    object: str = ""
    subject_id: str = ""
    object_id: str = ""
    claim_type: str = ""
    assertion_kind: str = ""


@dataclass(frozen=True)
class ParsedClaimFrame:
    """Canonical structured claim frame (§5.1)."""

    claim_id: str
    parser_mode: str                  # "rule" | "neural" | "hybrid"
    frame_kind: str                   # "single_drug_role" | "pair_pk" | "pair_pd" | "unparsed"
    polarity: str                     # "affirmed" | "negated"
    modality: str                     # "asserted" | "hedged"
    # --- Single-drug role slots (Task 6) ---
    drug_id: str = ""
    drug_name: str = ""
    claimed_role: str = ""
    target_domain: str = ""           # "pk" | "pd" | ""
    target_canonical: str = ""
    target_surface: str = ""
    target_specificity: str = ""      # "specific" | "subfamily" | "family" | ""
    potency: str = ""                 # "strong" | "moderate" | "weak" | ""
    exclusivity: bool = False
    # --- Pair-interaction slots (Task 5) ---
    perp_drug_id: str = ""
    perp_drug_name: str = ""
    victim_drug_id: str = ""
    victim_drug_name: str = ""
    effect_direction: str = ""        # "increases" | "decreases" | "" (NORMALIZED TO VICTIM EXPOSURE)
    raw_direction: str = ""           # direction before clearance/metabolism inversion
    effect_metric: str = ""           # "exposure" | "clearance_metabolism" | "toxicity_effect" | "efficacy" | ""
    named_target_canonical: str = ""
    pd_relation_kind: str = ""        # "additive_overlapping" | "antagonistic_counteractive" | "generic_pd" | ""
    parse_confidence: str = "low"     # "high" | "medium" | "low"
    parse_notes: str = ""
    latency_sec: float = 0.0
    cost_usd: float = 0.0


@dataclass(frozen=True)
class NeuralParseRecord:
    """Raw persisted JSON output from `gpt-4o-mini` (`frame_parse_v1`), pre-grounding."""

    cache_key: str
    prompt_version: str
    claim_id: str
    raw_json: dict[str, Any]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_sec: float
    timestamp: str = ""
    failed: bool = False

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "prompt_version": self.prompt_version,
            "claim_id": self.claim_id,
            "raw_json": dict(self.raw_json),
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "cost_usd": float(self.cost_usd),
            "latency_sec": float(self.latency_sec),
            "timestamp": self.timestamp or dt.datetime.now(dt.timezone.utc).isoformat(),
        }

    @classmethod
    def from_cache_dict(cls, rec: dict[str, Any]) -> "NeuralParseRecord":
        return cls(
            cache_key=str(rec["cache_key"]),
            prompt_version=str(rec.get("prompt_version") or PARSER_PROMPT_VERSION),
            claim_id=str(rec["claim_id"]),
            raw_json=dict(rec.get("raw_json") or {}),
            input_tokens=int(rec.get("input_tokens", 0)),
            output_tokens=int(rec.get("output_tokens", 0)),
            cost_usd=float(rec.get("cost_usd", 0.0)),
            latency_sec=float(rec.get("latency_sec", 0.0)),
            timestamp=str(rec.get("timestamp") or ""),
            failed=False,
        )


@dataclass(frozen=True)
class NeuralParseEstimate:
    """Dry-run cost preview for neural claim-frame parsing."""

    n_total: int
    n_cached: int
    n_to_call: int
    est_input_tokens: int
    est_output_tokens: int
    est_cost_usd: float
    model: str = PARSER_MODEL


# ---------------------------------------------------------------------------
# Cache Helper
# ---------------------------------------------------------------------------


def make_frame_cache_key(
    claim_id: str,
    claim_text: str,
    prompt_version: str = PARSER_PROMPT_VERSION,
) -> str:
    payload = f"{prompt_version}|{claim_id}|{claim_text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class ClaimFrameCache:
    """Thread-safe append-only JSONL cache for Phase 4 neural claim frames; never caches failures."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._store: dict[str, NeuralParseRecord] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = NeuralParseRecord.from_cache_dict(json.loads(line))
                    self._store[rec.cache_key] = rec

    def get(self, cache_key: str) -> NeuralParseRecord | None:
        with self._lock:
            return self._store.get(cache_key)

    def put(self, record: NeuralParseRecord) -> None:
        if record.failed or not record.raw_json:
            return
        with self._lock:
            self._store[record.cache_key] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record.to_cache_dict(), ensure_ascii=False) + "\n")
                fh.flush()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


# ---------------------------------------------------------------------------
# Deterministic Regex Bank (§5.2)
# ---------------------------------------------------------------------------

_NEGATION_RE = re.compile(
    r"(?:"
    r"\bdoes\s+not\b|\bdo\s+not\b|\bdid\s+not\b|\bis\s+not\b|\bare\s+not\b|\bwas\s+not\b"
    r"|\bcannot\b|\bcan\s+not\b|\bnever\b|\bneither\b|\bnor\b|\blacks?\b|\blacking\b"
    r"|\bwithout\b|\bminimal\s+to\s+no\b|\bunlikely\b|\bnot\s+(?:a|an|significantly|substantially|primarily|predominantly|mainly|known|well|evidenced|expected|metabolized|metabolised|inhibit|induce|interact|affect)"
    r"|\b(?:has|have|shows?|showing|with|there\s+is|there\s+are)\s+no\b"
    r"|\bno\s+(?:documented|relevant|direct|known|significant|established|clinical|pharmacokinetic|pharmacodynamic|pk|pd|interaction|interactions|effect|effects|evidence|shared|clear|major|meaningful|expected|inhibitory|inducing)\b"
    r"|\babsence\s+of\b|\bfails?\s+to\b"
    r")",
    re.IGNORECASE,
)

_MODALITY_HEDGE_RE = re.compile(
    r"\b(?:may|might|can|could|potential(?:ly)?|possibl[ey]|theoretically|likely|suggests?|"
    r"appears?\s+to|modestly|if\s+it|hypothetically)\b",
    re.IGNORECASE,
)

_POTENCY_STRONG_RE = re.compile(
    r"\b(?:strong(?:ly)?|potent(?:ly)?|major\s+inhibitor|major\s+inducer|markedly)\b",
    re.IGNORECASE,
)
_POTENCY_MODERATE_RE = re.compile(r"\bmoderate(?:ly)?\b", re.IGNORECASE)
_POTENCY_WEAK_RE = re.compile(
    r"\b(?:weak(?:ly)?|mild(?:ly)?|minor\s+inhibitor|minor\s+inducer)\b",
    re.IGNORECASE,
)

_EXCLUSIVITY_RE = re.compile(
    r"\b(?:primarily|predominantly|mainly|exclusively|solely|chiefly|largely|principally|"
    r"major\s+(?:metabolic\s+)?pathway|major\s+route|primary\s+(?:metabolic\s+)?pathway)\b",
    re.IGNORECASE,
)

# Specific / subfamily PK targets in claim text
_PK_SPECIFIC_RE = re.compile(
    r"(?:(?:cytochrome\s+)?P[-\s]?450\s*[-]?\s*(?:1A2|2A6|2B6|2C8|2C9|2C18|2C19|2D6|2D7|2E1|1A1|3A4/5|3A4|3A5|3A7|3A)\b"
    r"|CYP\s*(?:450)?\s*[-]?\s*(?:1A2|2A6|2B6|2C8|2C9|2C18|2C19|2D6|2D7|2E1|1A1|3A4/5|3A4|3A5|3A7|3A)\b"
    r"|\bP[-\s]?gp\b|\bP[-\s]?glycoprotein\b|\bABCB1\b|\bMDR-?1\b"
    r"|\bBCRP\b|\bABCG2\b|breast\s+cancer\s+resistance\s+protein"
    r"|\bOATP[-\s]?1B1\b|\bSLCO1B1\b|\bOATP[-\s]?1B3\b|\bSLCO1B3\b|\bOATP[-\s]?1B\b"
    r"|\bOAT[-\s]?1\b|\bOAT[-\s]?3\b|\bOCT[-\s]?1\b|\bOCT[-\s]?2\b"
    r"|\bMATE[-\s]?1\b|\bSLC47A1\b|\bMATE[-\s]?2-?K?\b|\bSLC47A2\b"
    r"|\bUGT\s*[-]?\s*\d+[A-Z]\d+\b|\bBSEP\b|\bABCB11\b)",
    re.IGNORECASE,
)

_PK_FAMILY_RE = re.compile(
    r"(?:\b(?:cytochrome\s+P[-\s]?450|CYP\s*(?:450)?)\s*(?:enzymes?|isoenzymes?|isoforms?|system|pathways?|superfamily)?\b"
    r"|\bOATPs?\b|organic\s+anion[-\s]transporting\s+polypeptides?"
    r"|\bOATs?\b|organic\s+anion\s+transporters?"
    r"|\bOCTs?\b|organic\s+cation\s+transporters?"
    r"|\bUGTs?\b|UDP[-\s]?glucuronosyltransferases?"
    r"|\befflux\s+transporters?\b)",
    re.IGNORECASE,
)

# Single-drug PK role patterns
_PK_SUBSTRATE_CUE_RE = re.compile(
    r"\b(?:substrate\s+of|metaboli[sz]ed\b|biotransformed\b|transported\s+by|"
    r"eliminated\s+(?:(?:primarily|predominantly|mainly|largely|exclusively)\s+)?(?:by|via|through)|"
    r"cleared\s+(?:(?:primarily|predominantly|mainly|largely|exclusively)\s+)?(?:by|via|through)|"
    r"undergoes\s+(?:[\w\s]{0,25})?metabolism\s+(?:by|via|through)|"
    r"metabolism\s+(?:is\s+)?(?:(?:primarily|predominantly|mainly)\s+)?(?:mediated\s+)?by)\b",
    re.IGNORECASE,
)
_PK_INHIBITOR_CUE_RE = re.compile(
    r"\b(?:inhibitors?\b|inhibits?\b|inhibiting\b|inhibition\s+of|blockers?\b|blocks?\b|blocking\b)\b",
    re.IGNORECASE,
)
_PK_INDUCER_CUE_RE = re.compile(
    r"\b(?:inducers?\b|induces?\b|inducing\b|induction\s+of|upregulates?\b|upregulating\b)\b",
    re.IGNORECASE,
)
_ACTIVE_ENZYME_METABOLIZES_RE = re.compile(
    r"\b(?:metaboli[sz]es|biotransforms|clears|eliminates|transports|breaks\s+down|hydroxylates|oxidizes)\b",
    re.IGNORECASE,
)

# Single-drug PD patterns
_PD_PREP_NOUN_RE = re.compile(
    r"\b(?:is|are|acts?\s+as|functions?\s+as)\s+(?:a|an)\s+"
    r"(?:(?:strong|potent|moderate|weak|mild|selective|non-?selective|competitive|reversible|irreversible|"
    r"partial|inverse|direct|indirect|dual|oral|systemic|specific)\s+){0,3}"
    r"(?P<role>inhibitor|antagonist|blocker|agonist|activator|opener|modulator|binder)\s+of\s+"
    r"(?:the\s+)?(?P<target>[^.;,]{3,80})",
    re.IGNORECASE,
)
_PD_POST_NOUN_RE = re.compile(
    r"\b(?:is|are|acts?\s+as|functions?\s+as)\s+(?:a|an)\s+"
    r"(?:(?:strong|potent|moderate|weak|mild|selective|non-?selective|competitive|reversible|irreversible|"
    r"direct|indirect|dual|oral|systemic|specific)\s+){0,3}"
    r"(?P<target>[^.;,]{3,80}?)\s+"
    r"(?P<role>inhibitor|antagonist|blocker|agonist|activator|opener|modulator|binder)\b",
    re.IGNORECASE,
)
_PD_VERB_RE = re.compile(
    r"\b(?:(?:primarily|predominantly|mainly|selectively|competitively|reversibly|irreversibly|directly|potently|strongly|weakly)\s+)?"
    r"(?P<role>inhibits|antagoni[sz]es|blocks|activates|stimulates|opens|agoni[sz]es|modulates|binds\s+to|blocking|inhibiting|antagoni[sz]ing|activating|stimulating)\s+"
    r"(?:the\s+)?(?P<target>[^.;,]{3,80})",
    re.IGNORECASE,
)

# Pair-interaction direction, metric & voice patterns
_DIR_INCREASE_RE = re.compile(
    r"\b(?:increas(?:e|es|ed|ing)|elevat(?:e|es|ed|ing)|rais(?:e|es|ed|ing)|enhanc(?:e|es|ed|ing)|"
    r"prolong(?:s|ed|ing)?|boost(?:s|ed|ing)?|accelerat(?:e|es|ed|ing)|potentiate(?:s|d|ing)?|"
    r"higher\s+(?:plasma\s+|serum\s+)?(?:levels?|concentrations?|exposure)|"
    r"greater\s+(?:plasma\s+|serum\s+)?(?:levels?|concentrations?|exposure))\b",
    re.IGNORECASE,
)
_DIR_DECREASE_RE = re.compile(
    r"\b(?:decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|lower(?:s|ed|ing)?|diminish(?:e|es|ed|ing)|"
    r"slow(?:s|ed|ing)?|impair(?:s|ed|ing)?|attenuat(?:e|es|ed|ing)|suppress(?:e|es|ed|ing)|"
    r"lessen(?:s|ed|ing)?|inhibit(?:s|ed|ing)?\s+(?:the\s+)?(?:metabolism|clearance|elimination|breakdown|hepatic\s+metabolism))\b",
    re.IGNORECASE,
)
_DIR_ALTERS_RE = re.compile(
    r"\b(?:alter(?:s|ed|ing)?|modif(?:y|ies|ied|ying)|affect(?:s|ed|ing)?|chang(?:e|es|ed|ing)|influence(?:s|d|ing)?)\b",
    re.IGNORECASE,
)
_PASSIVE_BY_RE = re.compile(
    r"\b(?:is|are|was|were|be|being|been)\s+"
    r"(?:(?:significantly|markedly|substantially|modestly|potentially|further)\s+)?"
    r"(?:increased|elevated|raised|enhanced|prolonged|accelerated|decreased|reduced|lowered|diminished|inhibited|slowed|impaired|attenuated|altered)\s+by\b",
    re.IGNORECASE,
)

_METRIC_CLEARANCE_RE = re.compile(
    r"\b(?:clearance|metabolism|metabolic\s+(?:clearance|elimination|breakdown)|elimination|breakdown|biotransformation|oxidation|glucuronidation)\b",
    re.IGNORECASE,
)
_METRIC_EXPOSURE_RE = re.compile(
    r"\b(?:plasma\s+(?:levels?|concentrations?)|serum\s+(?:levels?|concentrations?)|"
    r"blood\s+(?:levels?|concentrations?)|concentrations?|levels?|exposure|auc|cmax|"
    r"bioavailability|systemic\s+exposure|accumulation|half[-\s]?life)\b",
    re.IGNORECASE,
)
_METRIC_TOXICITY_RE = re.compile(
    r"\b(?:toxicity|adverse\s+effects?|side\s+effects?|sedation|bleeding|risk\s+of|toxic\s+effects?)\b",
    re.IGNORECASE,
)
_METRIC_EFFICACY_RE = re.compile(
    r"\b(?:efficacy|effectiveness|therapeutic\s+effects?)\b",
    re.IGNORECASE,
)

_PD_ANTAG_RE = re.compile(
    r"\b(?:antagoni[sz](?:e|es|ed|ing|istic)|counteract(?:s|ed|ing)?|oppos(?:e|es|ed|ing)|"
    r"blunt(?:s|ed|ing)?|offset(?:s|ting)?|revers(?:e|es|ed|ing)|pharmacodynamic\s+antagonism)\b",
    re.IGNORECASE,
)
_PD_ADDITIVE_RE = re.compile(
    r"\b(?:additive|overlapping|synergistic|synergism|combined\s+(?:pharmacodynamic|sedative|hypotensive|"
    r"serotonergic|anticholinergic|qt|bleeding|cns|inhibitory|depressant|analgesic|anticoagulant)|"
    r"both\s+(?:inhibit|block|antagoni[sz]e|activate|stimulate|prolong|cause|depress))\b",
    re.IGNORECASE,
)
_PD_GENERIC_RE = re.compile(
    r"\b(?:pharmacodynamic\s+interaction|pd\s+interaction|shared\s+(?:target|receptor|pathway|mechanism))\b",
    re.IGNORECASE,
)

_PD_ROLE_VERB_NORM: dict[str, str] = {
    "inhibits": "inhibitor",
    "inhibiting": "inhibitor",
    "inhibitor": "inhibitor",
    "antagonizes": "antagonist",
    "antagonises": "antagonist",
    "antagonizing": "antagonist",
    "antagonising": "antagonist",
    "antagonist": "antagonist",
    "blocks": "blocker",
    "blocking": "blocker",
    "blocker": "blocker",
    "activates": "activator",
    "activating": "activator",
    "activator": "activator",
    "stimulates": "activator",
    "stimulating": "activator",
    "opens": "opener",
    "opener": "opener",
    "agonizes": "agonist",
    "agonises": "agonist",
    "agonist": "agonist",
    "modulates": "modulator",
    "modulator": "modulator",
    "binds to": "binder",
    "binder": "binder",
}


# ---------------------------------------------------------------------------
# Shared Extraction Helpers
# ---------------------------------------------------------------------------


def detect_claim_polarity(text: str) -> str:
    return "negated" if _NEGATION_RE.search(str(text or "")) else "affirmed"


def detect_claim_modality(text: str) -> str:
    return "hedged" if _MODALITY_HEDGE_RE.search(str(text or "")) else "asserted"


def extract_potency(text: str) -> str:
    s = str(text or "")
    if _POTENCY_STRONG_RE.search(s):
        return "strong"
    if _POTENCY_MODERATE_RE.search(s):
        return "moderate"
    if _POTENCY_WEAK_RE.search(s):
        return "weak"
    return ""


def detect_exclusivity(text: str) -> bool:
    return bool(_EXCLUSIVITY_RE.search(str(text or "")))


def extract_pk_target(text: str) -> tuple[str, str, str, str]:
    """Extract `(target_canonical, target_surface, target_domain, target_specificity)` from `text`.

    Prefers specific/subfamily PK targets over family-level targets. Correctly routes non-PK
    `normalisation.py` proteins (`PTGS1/2`, `MAOA/B`, `SLC6A2/3/4`) to `target_domain="pd"`.
    """
    s = str(text or "")
    if not s:
        return ("", "", "", "")

    m = _PK_SPECIFIC_RE.search(s)
    if m:
        surf = m.group(0).strip()
        if re.search(r"3A4/5\b", surf, re.IGNORECASE):
            return ("CYP3A", surf, "pk", "subfamily")
        if re.search(r"\bOATP[-\s]?1B\b(?!\d)", surf, re.IGNORECASE):
            return ("OATP1B", surf, "pk", "subfamily")
        if re.search(r"\bBSEP\b|\bABCB11\b", surf, re.IGNORECASE):
            return ("ABCB11", surf, "pk", "specific")
        key = resolve_pk_mention(surf)
        if key is not None and key.specificity == NORM_SPECIFIC:
            domain = "pk" if key.family in PK_FAMILIES else "pd"
            spec = "subfamily" if key.canonical in {"CYP3A", "OATP1B"} else "specific"
            return (key.canonical, surf, domain, spec)

    # Check non-PK named proteins handled by normalisation.py (COX-1/2, MAO-A/B, SERT/NET/DAT).
    key_any = resolve_pk_mention(s)
    if key_any is not None and key_any.specificity == NORM_SPECIFIC:
        domain = "pk" if key_any.family in PK_FAMILIES else "pd"
        spec = "subfamily" if key_any.canonical in {"CYP3A", "OATP1B"} else "specific"
        return (key_any.canonical, key_any.canonical, domain, spec)

    mf = _PK_FAMILY_RE.search(s)
    if mf:
        surf = mf.group(0).strip()
        low = surf.lower()
        if "cyp" in low or "p-450" in low or "p450" in low:
            return ("CYP", surf, "pk", "family")
        if "oatp" in low or "anion-transporting" in low or "anion transporting" in low:
            return ("OATP", surf, "pk", "family")
        if "ugt" in low or "glucuronosyl" in low:
            return ("UGT", surf, "pk", "family")
        if "oat" in low or "anion transporter" in low:
            return ("OAT", surf, "pk", "family")
        if "oct" in low or "cation transporter" in low:
            return ("OCT", surf, "pk", "family")
        if "efflux" in low:
            return ("P-gp", surf, "pk", "family")

    if key_any is not None and key_any.specificity == NORM_FAMILY:
        domain = "pk" if key_any.family in PK_FAMILIES else "pd"
        return (key_any.canonical, key_any.surface, domain, "family")

    return ("", "", "", "")


def _find_drug_mentions(
    claim: ClaimInput,
    db_names: DrugBankNames | None = None,
) -> list[tuple[int, int, str, str]]:
    """Find ordered `(start, end, drugbank_id, drug_name)` mentions of known focal drugs in `claim_text`."""
    text = claim.claim_text or ""
    if not text:
        return []

    candidates: dict[str, set[str]] = {}
    display_name: dict[str, str] = {}

    def _add(name: str, dbid: str) -> None:
        n = str(name or "").strip()
        d = str(dbid or "").strip()
        if not d and n and db_names is not None:
            d = db_names.resolve(n) or ""
        if not d:
            return
        if not n and db_names is not None:
            n = db_names.common.get(d, d)
        if d not in display_name and n:
            display_name[d] = n
        aliases = candidates.setdefault(d, set())
        if n:
            aliases.add(n)
            s = strip_salt(n)
            if len(s) >= 4:
                aliases.add(s)
        if db_names is not None and d in db_names.common:
            common = db_names.common[d]
            if common:
                aliases.add(common)

    _add(claim.drug_a, claim.drug_a_id)
    _add(claim.drug_b, claim.drug_b_id)
    if claim.subject and (claim.subject_id.startswith("DB") or not claim.subject_id):
        _add(claim.subject, claim.subject_id if claim.subject_id.startswith("DB") else "")
    if claim.object and (claim.object_id.startswith("DB") or not claim.object_id):
        _add(claim.object, claim.object_id if claim.object_id.startswith("DB") else "")

    mentions: list[tuple[int, int, str, str]] = []
    for dbid, aliases in candidates.items():
        best: tuple[int, int] | None = None
        for alias in sorted(aliases, key=len, reverse=True):
            if len(alias) < 3:
                continue
            m = re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", text, re.IGNORECASE)
            if m:
                if best is None or m.start() < best[0]:
                    best = (m.start(), m.end())
        if best is not None:
            mentions.append((best[0], best[1], dbid, display_name.get(dbid, dbid)))

    # Fallback: if an adversarial partner_swap introduced a new DrugBank drug name not in
    # (drug_a, drug_b), check capitalized words / object tokens via DrugBankNames when <2 found.
    if db_names is not None and len(mentions) < 2:
        known_ids = {m[2] for m in mentions}
        for tok_m in re.finditer(r"\b[A-Za-z][A-Za-z0-9\-]{4,}\b", text):
            w = tok_m.group(0)
            if w.lower() in {
                "plasma", "serum", "blood", "levels", "level", "concentrations", "concentration",
                "exposure", "clearance", "metabolism", "elimination", "inhibitor", "inducer",
                "substrate", "enzyme", "enzymes", "isoform", "isoforms", "receptor", "receptors",
                "channel", "channels", "transporter", "transporters", "interaction", "interactions",
                "toxicity", "effects", "effect", "efficacy", "primarily", "predominantly",
                "strong", "moderate", "weak", "increases", "decreases", "reduces", "inhibits",
                "induces", "metabolized", "cytochrome", "pharmacokinetic", "pharmacodynamic",
                "coadministration", "concomitant", "concurrent", "combined", "additive",
                "antagonist", "agonist", "blocker", "activator", "protein", "active", "inactive",
                "hepatic", "renal", "systemic", "clinical", "documented", "significant",
            }:
                continue
            resolved = db_names.resolve(w)
            if resolved and resolved not in known_ids:
                # Only accept if exact common name match (avoids stray synonym hits like "water", "acid")
                common = db_names.common.get(resolved, "")
                if norm_drug_name(common) == norm_drug_name(w):
                    known_ids.add(resolved)
                    mentions.append((tok_m.start(), tok_m.end(), resolved, common))

    mentions.sort(key=lambda x: x[0])
    return mentions


# ---------------------------------------------------------------------------
# Rule-Based Parser (`rule_parser`, $0.00, §5.2)
# ---------------------------------------------------------------------------


def parse_claim_rule(
    claim: ClaimInput,
    *,
    role_kb: UnifiedRoleKB | None = None,
    db_names: DrugBankNames | None = None,
) -> ParsedClaimFrame:
    """Deterministic `$0.00` claim-frame parser covering single-drug PK/PD and pair PK/PD claims."""
    t0 = time.perf_counter()
    text = _WS_RE.sub(" ", str(claim.claim_text or "").strip())
    polarity = detect_claim_polarity(text)
    modality = detect_claim_modality(text)
    potency = extract_potency(text)
    exclusivity = detect_exclusivity(text)
    mentions = _find_drug_mentions(claim, db_names=db_names)

    pk_canon, pk_surf, pk_domain, pk_spec = extract_pk_target(text)

    # ------------------------------------------------------------------
    # Branch A: Pair-interaction claim (>= 2 distinct drugs mentioned)
    # ------------------------------------------------------------------
    if len(mentions) >= 2:
        d1 = mentions[0]
        d2 = mentions[1]
        named_pk = pk_canon if (pk_domain == "pk" and pk_spec in ("specific", "subfamily")) else ""

        # Detect direction (raw) & metric
        inc_m = _DIR_INCREASE_RE.search(text)
        dec_m = _DIR_DECREASE_RE.search(text)
        raw_dir = ""
        dir_pos = -1
        if inc_m and dec_m:
            # Prefer the verb that governs the victim metric (or whichever comes first after drug 1)
            if inc_m.start() < dec_m.start():
                raw_dir, dir_pos = "increases", inc_m.start()
            else:
                raw_dir, dir_pos = "decreases", dec_m.start()
        elif inc_m:
            raw_dir, dir_pos = "increases", inc_m.start()
        elif dec_m:
            raw_dir, dir_pos = "decreases", dec_m.start()
        else:
            alt_m = _DIR_ALTERS_RE.search(text)
            if alt_m:
                raw_dir, dir_pos = "alters", alt_m.start()

        # Check clearance/metabolism vs exposure vs efficacy vs toxicity metric
        has_clearance = bool(_METRIC_CLEARANCE_RE.search(text))
        has_exposure = bool(_METRIC_EXPOSURE_RE.search(text)) or bool(
            re.search(r"\b(?:pharmacokinetics|pk\s+profile|disposition)\b", text, re.IGNORECASE)
        )
        has_efficacy = bool(_METRIC_EFFICACY_RE.search(text))
        has_toxicity = bool(_METRIC_TOXICITY_RE.search(text))

        # Determine whether the direction verb specifically modifies clearance/metabolism.
        # (e.g., "reduces clearance of B" / "inhibits metabolism of B" / "increases metabolism of B")
        effect_metric = ""
        if has_clearance and not has_exposure:
            effect_metric = "clearance_metabolism"
        elif has_clearance and has_exposure:
            # Look at which metric is closer to the direction verb
            cl_m = _METRIC_CLEARANCE_RE.search(text)
            ex_m = _METRIC_EXPOSURE_RE.search(text)
            if dir_pos >= 0 and cl_m and ex_m and abs(cl_m.start() - dir_pos) < abs(ex_m.start() - dir_pos):
                effect_metric = "clearance_metabolism"
            else:
                effect_metric = "exposure"
        elif has_exposure:
            effect_metric = "exposure"
        elif has_efficacy:
            effect_metric = "efficacy"
        elif has_toxicity:
            effect_metric = "toxicity_effect"

        # Determine perpetrator vs victim (active vs passive voice + symmetric coadministration)
        passive_m = _PASSIVE_BY_RE.search(text)
        if passive_m:
            # In passive voice ("levels of B are increased by A"), drug after "by" is perpetrator.
            by_end = passive_m.end()
            after_by = [m for m in mentions if m[0] >= by_end - 2]
            before_by = [m for m in mentions if m[0] < passive_m.start()]
            if after_by and before_by:
                perp = after_by[0]
                victim = before_by[0]
            else:
                perp, victim = d2, d1
        elif dir_pos >= 0 and d1[1] <= dir_pos and d2[1] <= dir_pos:
            # Symmetric subject ("Co-administration of A and B increases risk/levels of A"):
            # if only one of the two drugs is re-mentioned in the predicate after the direction verb,
            # that drug is the victim and the other is the perpetrator.
            tail = text[dir_pos:]
            d1_in_tail = _drug_appears_in_claim(d1[3], tail)
            d2_in_tail = _drug_appears_in_claim(d2[3], tail)
            if d1_in_tail and not d2_in_tail:
                perp, victim = d2, d1
            else:
                perp, victim = d1, d2
        else:
            perp, victim = d1, d2

        # Normalize direction to VICTIM EXPOSURE (clearance/metabolism inversion!)
        effect_dir = raw_dir
        if effect_metric == "clearance_metabolism" and raw_dir in ("increases", "decreases"):
            effect_dir = "increases" if raw_dir == "decreases" else "decreases"

        # Check PD relation cues if no PK exposure/clearance direction was detected
        pd_kind = ""
        if _PD_ANTAG_RE.search(text):
            pd_kind = "antagonistic_counteractive"
        elif _PD_ADDITIVE_RE.search(text):
            pd_kind = "additive_overlapping"
        elif _PD_GENERIC_RE.search(text):
            pd_kind = "generic_pd"

        if effect_dir and effect_metric in ("exposure", "clearance_metabolism", "toxicity_effect", "efficacy"):
            return ParsedClaimFrame(
                claim_id=claim.claim_id,
                parser_mode="rule",
                frame_kind="pair_pk",
                polarity=polarity,
                modality=modality,
                perp_drug_id=perp[2],
                perp_drug_name=perp[3],
                victim_drug_id=victim[2],
                victim_drug_name=victim[3],
                effect_direction=effect_dir,
                raw_direction=raw_dir,
                effect_metric=effect_metric,
                named_target_canonical=named_pk,
                parse_confidence="high" if effect_metric in ("exposure", "clearance_metabolism") else "medium",
                parse_notes=f"pair_pk:{'passive' if passive_m else 'active'}:{effect_metric}",
                latency_sec=time.perf_counter() - t0,
            )

        if pd_kind:
            return ParsedClaimFrame(
                claim_id=claim.claim_id,
                parser_mode="rule",
                frame_kind="pair_pd",
                polarity=polarity,
                modality=modality,
                perp_drug_id=d1[2],
                perp_drug_name=d1[3],
                victim_drug_id=d2[2],
                victim_drug_name=d2[3],
                pd_relation_kind=pd_kind,
                parse_confidence="medium",
                parse_notes=f"pair_pd:{pd_kind}",
                latency_sec=time.perf_counter() - t0,
            )

        # Negated or generic PK pair claim (e.g., "A has no pharmacokinetic interaction with B")
        if re.search(r"\b(?:pharmacokinetic|pk\s+interaction|interact(?:s|ion)?|cyp|enzyme|transporter)\b", text, re.IGNORECASE):
            return ParsedClaimFrame(
                claim_id=claim.claim_id,
                parser_mode="rule",
                frame_kind="pair_pk",
                polarity=polarity,
                modality=modality,
                perp_drug_id=perp[2],
                perp_drug_name=perp[3],
                victim_drug_id=victim[2],
                victim_drug_name=victim[3],
                effect_direction=effect_dir,
                raw_direction=raw_dir,
                effect_metric=effect_metric,
                named_target_canonical=named_pk,
                parse_confidence="low",
                parse_notes="pair_pk:generic_or_negated",
                latency_sec=time.perf_counter() - t0,
            )

    # ------------------------------------------------------------------
    # Branch B: Single-drug role claim (1 focal drug mentioned)
    # ------------------------------------------------------------------
    if len(mentions) == 1:
        focal = mentions[0]
        drug_start, _, drug_id, drug_name = focal

        # B1: PK target (specific, subfamily, or family)
        if pk_domain == "pk" and pk_canon:
            role = ""
            # Handle active enzyme voice: "CYP3A4 metabolizes Drug B"
            target_pos = text.lower().find(pk_surf.lower())
            if target_pos >= 0 and target_pos < drug_start and _ACTIVE_ENZYME_METABOLIZES_RE.search(text[target_pos:drug_start]):
                role = "substrate"
            else:
                sub_m = _PK_SUBSTRATE_CUE_RE.search(text)
                inh_m = _PK_INHIBITOR_CUE_RE.search(text)
                ind_m = _PK_INDUCER_CUE_RE.search(text)
                cands: list[tuple[int, str]] = []
                if sub_m:
                    cands.append((sub_m.start(), "substrate"))
                if inh_m:
                    cands.append((inh_m.start(), "inhibitor"))
                if ind_m:
                    cands.append((ind_m.start(), "inducer"))
                if cands:
                    # Pick the role cue closest after the focal drug (or earliest if before).
                    after = [c for c in cands if c[0] >= drug_start]
                    role = min(after, key=lambda x: x[0])[1] if after else min(cands, key=lambda x: x[0])[1]

            if role:
                return ParsedClaimFrame(
                    claim_id=claim.claim_id,
                    parser_mode="rule",
                    frame_kind="single_drug_role",
                    polarity=polarity,
                    modality=modality,
                    drug_id=drug_id,
                    drug_name=drug_name,
                    claimed_role=role,
                    target_domain="pk",
                    target_canonical=pk_canon,
                    target_surface=pk_surf,
                    target_specificity=pk_spec,
                    potency=potency if role in ("inhibitor", "inducer") else "",
                    exclusivity=exclusivity,
                    parse_confidence="high" if pk_spec in ("specific", "subfamily") else "medium",
                    parse_notes=f"single_pk:{role}:{pk_spec}",
                    latency_sec=time.perf_counter() - t0,
                )

        # B2: PD target via explicit PD noun/verb patterns
        for pat in (_PD_PREP_NOUN_RE, _PD_POST_NOUN_RE, _PD_VERB_RE):
            m = pat.search(text)
            if not m:
                continue
            raw_role = _WS_RE.sub(" ", m.group("role").strip().lower())
            role = _PD_ROLE_VERB_NORM.get(raw_role, "")
            target_surf = m.group("target").strip(" .,:;()")
            if not role or len(target_surf) < 3:
                continue
            # Avoid accidentally matching generic clinical outcomes as molecular targets
            if re.match(r"^(?:the\s+)?(?:risk|effects?|symptoms?|pain|inflammation|bleeding|sedation|blood\s+pressure)\b", target_surf, re.IGNORECASE):
                continue

            t_canon = ""
            t_spec = "family"
            if pk_domain == "pd" and pk_canon:
                t_canon = pk_canon
                t_spec = pk_spec
            if role_kb is not None:
                rc, rsym, _ = role_kb.resolve_pd_target(target_surf)
                if rc:
                    t_canon = rc
                    t_spec = "specific"
                elif rsym:
                    t_canon = rsym
                    t_spec = "specific"
            if not t_canon:
                t_canon = normalize_pd_phrase(target_surf)

            return ParsedClaimFrame(
                claim_id=claim.claim_id,
                parser_mode="rule",
                frame_kind="single_drug_role",
                polarity=polarity,
                modality=modality,
                drug_id=drug_id,
                drug_name=drug_name,
                claimed_role=role,
                target_domain="pd",
                target_canonical=t_canon,
                target_surface=target_surf,
                target_specificity=t_spec,
                potency=potency,
                exclusivity=exclusivity,
                parse_confidence="high" if t_spec == "specific" else "medium",
                parse_notes=f"single_pd:{role}:{t_spec}",
                latency_sec=time.perf_counter() - t0,
            )

    return ParsedClaimFrame(
        claim_id=claim.claim_id,
        parser_mode="rule",
        frame_kind="unparsed",
        polarity=polarity,
        modality=modality,
        potency=potency,
        exclusivity=exclusivity,
        parse_confidence="low",
        parse_notes="rule_unparsed",
        latency_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Neural Claim-Frame Parser (`gpt-4o-mini`, `frame_parse_v1`, §5.3)
# ---------------------------------------------------------------------------

_NEURAL_SYSTEM_PROMPT = (
    "You are a pharmacology claim parser. Given ONLY a single claim sentence and two context drug names, "
    "extract its structured semantic frame into strict JSON with no extra commentary.\n"
    "Rules:\n"
    "1. frame_kind:\n"
    '   - "single_drug_role": claim asserts a single drug acts on or is metabolized/transported by an enzyme, transporter, receptor, channel, or molecular target.\n'
    '   - "pair_pk": claim asserts one drug alters the pharmacokinetics, exposure, concentration, clearance, metabolism, or toxicity/efficacy of another drug.\n'
    '   - "pair_pd": claim asserts two drugs share a pharmacodynamic interaction (additive/overlapping effects, antagonism, or shared-target PD interaction).\n'
    '   - "other": none of the above (e.g., indication, chemical class without molecular target, or uncheckable background).\n'
    '2. polarity: "negated" if the claim asserts an absence (e.g., does not inhibit, no interaction, not a substrate); else "affirmed".\n'
    '3. modality: "hedged" if hedged (may, might, can, could, potentially, possibly, likely); else "asserted".\n'
    '4. For pair_pk, ALWAYS normalize exposure_direction to the VICTIM drug exposure:\n'
    '   - Reducing clearance or inhibiting metabolism of the victim means exposure_direction="increases".\n'
    '   - Increasing metabolism or accelerating clearance of the victim means exposure_direction="decreases".\n'
    '   - In passive voice ("levels of B are increased by A"), perp_drug="A" and victim_drug="B".\n'
    '5. exclusivity: true ONLY when the claim explicitly asserts a primary/exclusive pathway '
    '("primarily", "predominantly", "mainly", "exclusively", "solely", "major pathway").\n'
    "6. Use ONLY drug names explicitly present in the claim text. Never invent drugs.\n"
    "Return ONLY valid JSON with exact keys:\n"
    '{"frame_kind":"single_drug_role|pair_pk|pair_pd|other",'
    '"polarity":"affirmed|negated",'
    '"modality":"asserted|hedged",'
    '"drug":"",'
    '"claimed_role":"inhibitor|inducer|substrate|antagonist|blocker|agonist|activator|opener|modulator|binder|none",'
    '"target_mention":"",'
    '"potency":"strong|moderate|weak|none",'
    '"exclusivity":false,'
    '"perp_drug":"",'
    '"victim_drug":"",'
    '"exposure_direction":"increases|decreases|none",'
    '"pd_relation_kind":"additive_overlapping|antagonistic_counteractive|generic_pd|none"}'
)


def build_neural_parser_messages(claim: ClaimInput) -> list[dict[str, str]]:
    user = (
        f"Context drug A: {claim.drug_a or '(none)'}\n"
        f"Context drug B: {claim.drug_b or '(none)'}\n"
        f"Claim: {claim.claim_text}"
    )
    return [
        {"role": "system", "content": _NEURAL_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def validate_neural_json(raw: Any) -> dict[str, Any] | None:
    """Return normalized neural frame dict if valid, else None (so malformed outputs are never cached)."""
    if not isinstance(raw, dict):
        return None
    fk = str(raw.get("frame_kind") or "").strip().lower()
    if fk not in {"single_drug_role", "pair_pk", "pair_pd", "other"}:
        return None
    pol = str(raw.get("polarity") or "").strip().lower()
    mod = str(raw.get("modality") or "").strip().lower()
    if pol == "hedged":
        pol = "affirmed"
        if not mod:
            mod = "hedged"
    elif pol in {"asserted", "positive", "neutral", "uncertain"}:
        pol = "affirmed"
    elif pol == "negative":
        pol = "negated"
    if pol not in VALID_POLARITIES:
        return None
    if mod in {"uncertain", "possible", "tentative"}:
        mod = "hedged"
    elif mod in {"certain", "definite", "affirmed"}:
        mod = "asserted"
    if mod not in VALID_MODALITIES:
        return None

    role = str(raw.get("claimed_role") or "").strip().lower()
    if role in {"none", "null", ""}:
        role = ""
    elif role not in VALID_ROLES:
        role = _PD_ROLE_VERB_NORM.get(role, "")

    pot = str(raw.get("potency") or "").strip().lower()
    if pot not in {"strong", "moderate", "weak"}:
        pot = ""

    exp_dir = str(raw.get("exposure_direction") or "").strip().lower()
    if exp_dir not in {"increases", "decreases"}:
        exp_dir = ""

    pd_rel = str(raw.get("pd_relation_kind") or "").strip().lower()
    if pd_rel not in {"additive_overlapping", "antagonistic_counteractive", "generic_pd"}:
        pd_rel = ""

    return {
        "frame_kind": fk,
        "polarity": pol,
        "modality": mod,
        "drug": str(raw.get("drug") or "").strip(),
        "claimed_role": role,
        "target_mention": str(raw.get("target_mention") or "").strip(),
        "potency": pot,
        "exclusivity": bool(raw.get("exclusivity", False)),
        "perp_drug": str(raw.get("perp_drug") or "").strip(),
        "victim_drug": str(raw.get("victim_drug") or "").strip(),
        "exposure_direction": exp_dir,
        "pd_relation_kind": pd_rel,
    }


def _drug_appears_in_claim(drug_name: str, claim_text: str) -> bool:
    if not drug_name or not claim_text:
        return False
    low_t = claim_text.lower()
    for cand in {norm_drug_name(drug_name), strip_salt(drug_name)}:
        if len(cand) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(cand)}(?![a-z0-9])", low_t):
            return True
    return False


def _ground_drug_name(
    raw_name: str,
    claim: ClaimInput,
    db_names: DrugBankNames | None = None,
) -> tuple[str, str]:
    """Deterministically ground a neural-extracted drug name to `(drugbank_id, canonical_name)`.

    Strictly rejects any drug name invented by the LLM that does not appear in `claim.claim_text`.
    """
    cand = str(raw_name or "").strip()
    if not cand:
        return ("", "")

    # Check against known claim pair drugs first
    known: list[tuple[str, str]] = []
    if claim.drug_a and claim.drug_a_id:
        known.append((claim.drug_a, claim.drug_a_id))
    if claim.drug_b and claim.drug_b_id:
        known.append((claim.drug_b, claim.drug_b_id))

    cand_norm = norm_drug_name(cand)
    cand_strip = strip_salt(cand)
    for kname, kid in known:
        if cand_norm in {norm_drug_name(kname), strip_salt(kname)} or cand_strip == strip_salt(kname):
            if _drug_appears_in_claim(kname, claim.claim_text) or _drug_appears_in_claim(cand, claim.claim_text):
                return (kid, kname)
            return ("", "")

    # Otherwise allow exact DrugBankNames match ONLY if the drug string actually appears in claim_text
    if db_names is not None and _drug_appears_in_claim(cand, claim.claim_text):
        dbid = db_names.resolve(cand)
        if dbid:
            return (dbid, db_names.common.get(dbid, cand))
    return ("", "")


def ground_neural_record(
    claim: ClaimInput,
    record: NeuralParseRecord,
    *,
    role_kb: UnifiedRoleKB | None = None,
    db_names: DrugBankNames | None = None,
) -> ParsedClaimFrame:
    """Convert a validated `NeuralParseRecord` into a strictly grounded `ParsedClaimFrame`."""
    data = record.raw_json
    fk_raw = str(data.get("frame_kind") or "other")
    fk = fk_raw if fk_raw in {"single_drug_role", "pair_pk", "pair_pd"} else "unparsed"
    polarity = str(data.get("polarity") or "affirmed")
    modality = str(data.get("modality") or "asserted")
    potency = str(data.get("potency") or "")
    exclusivity = bool(data.get("exclusivity", False))
    target_mention = str(data.get("target_mention") or "").strip()

    # Ground target mention deterministically
    t_canon, t_surf, t_dom, t_spec = ("", target_mention, "", "")
    if target_mention:
        pk_c, pk_s, pk_d, pk_sp = extract_pk_target(target_mention)
        if pk_c:
            t_canon, t_surf, t_dom, t_spec = pk_c, pk_s, pk_d, pk_sp
        else:
            t_dom = "pd"
            t_spec = "family"
            if role_kb is not None:
                rc, rsym, rname = role_kb.resolve_pd_target(target_mention)
                if rc:
                    t_canon, t_spec = rc, "specific"
                elif rsym:
                    t_canon, t_spec = rsym, "specific"
                else:
                    t_canon = rname or normalize_pd_phrase(target_mention)
            else:
                t_canon = normalize_pd_phrase(target_mention)

    if fk == "single_drug_role":
        drug_id, drug_name = _ground_drug_name(str(data.get("drug") or ""), claim, db_names=db_names)
        role = str(data.get("claimed_role") or "")
        if not drug_id or not role or not t_canon:
            fk = "unparsed"
        return ParsedClaimFrame(
            claim_id=claim.claim_id,
            parser_mode="neural",
            frame_kind=fk,
            polarity=polarity,
            modality=modality,
            drug_id=drug_id,
            drug_name=drug_name,
            claimed_role=role if fk != "unparsed" else "",
            target_domain=t_dom if fk != "unparsed" else "",
            target_canonical=t_canon if fk != "unparsed" else "",
            target_surface=t_surf if fk != "unparsed" else "",
            target_specificity=t_spec if fk != "unparsed" else "",
            potency=potency if fk != "unparsed" else "",
            exclusivity=exclusivity if fk != "unparsed" else False,
            parse_confidence="high" if (fk == "single_drug_role" and t_spec in ("specific", "subfamily")) else "low",
            parse_notes="neural_grounded" if fk != "unparsed" else "neural_dropped_ungrounded",
            latency_sec=record.latency_sec,
            cost_usd=record.cost_usd,
        )

    if fk in ("pair_pk", "pair_pd"):
        perp_id, perp_name = _ground_drug_name(str(data.get("perp_drug") or ""), claim, db_names=db_names)
        vic_id, vic_name = _ground_drug_name(str(data.get("victim_drug") or ""), claim, db_names=db_names)
        if not perp_id or not vic_id or perp_id == vic_id:
            # For symmetric pair_pd, fall back to the two drugs present in claim_text if grounded
            if fk == "pair_pd":
                mentions = _find_drug_mentions(claim, db_names=db_names)
                if len(mentions) >= 2:
                    perp_id, perp_name = mentions[0][2], mentions[0][3]
                    vic_id, vic_name = mentions[1][2], mentions[1][3]
        if not perp_id or not vic_id or perp_id == vic_id:
            return ParsedClaimFrame(
                claim_id=claim.claim_id,
                parser_mode="neural",
                frame_kind="unparsed",
                polarity=polarity,
                modality=modality,
                parse_confidence="low",
                parse_notes="neural_pair_dropped_ungrounded",
                latency_sec=record.latency_sec,
                cost_usd=record.cost_usd,
            )

        named_pk = t_canon if (t_dom == "pk" and t_spec in ("specific", "subfamily")) else ""
        exp_dir = str(data.get("exposure_direction") or "")
        pd_kind = str(data.get("pd_relation_kind") or "")
        return ParsedClaimFrame(
            claim_id=claim.claim_id,
            parser_mode="neural",
            frame_kind=fk,
            polarity=polarity,
            modality=modality,
            perp_drug_id=perp_id,
            perp_drug_name=perp_name,
            victim_drug_id=vic_id,
            victim_drug_name=vic_name,
            effect_direction=exp_dir if fk == "pair_pk" else "",
            raw_direction=exp_dir if fk == "pair_pk" else "",
            effect_metric="exposure" if (fk == "pair_pk" and exp_dir) else "",
            named_target_canonical=named_pk,
            pd_relation_kind=pd_kind if fk == "pair_pd" else "",
            parse_confidence="high" if ((fk == "pair_pk" and exp_dir) or (fk == "pair_pd" and pd_kind)) else "medium",
            parse_notes=f"neural_grounded:{fk}",
            latency_sec=record.latency_sec,
            cost_usd=record.cost_usd,
        )

    return ParsedClaimFrame(
        claim_id=claim.claim_id,
        parser_mode="neural",
        frame_kind="unparsed",
        polarity=polarity,
        modality=modality,
        parse_confidence="low",
        parse_notes="neural_other",
        latency_sec=record.latency_sec,
        cost_usd=record.cost_usd,
    )


def estimate_neural_parse_cost(
    claims: Sequence[ClaimInput],
    cache: ClaimFrameCache | None = None,
) -> NeuralParseEstimate:
    """Zero-API dry-run cost estimator for `gpt-4o-mini` neural claim-frame parsing."""
    n_cached = 0
    n_to_call = 0
    est_in = 0
    est_out = 0
    for c in claims:
        key = make_frame_cache_key(c.claim_id, c.claim_text)
        if cache is not None and cache.get(key) is not None:
            n_cached += 1
            continue
        n_to_call += 1
        user_chars = len(c.claim_text) + len(c.drug_a) + len(c.drug_b) + 45
        est_in += EST_SYSTEM_TOKENS + max(25, user_chars // 3)
        est_out += EST_OUTPUT_TOKENS

    cost = (est_in / 1_000_000.0) * GPT4O_MINI_PRICE_IN_PER_1M + (
        est_out / 1_000_000.0
    ) * GPT4O_MINI_PRICE_OUT_PER_1M
    return NeuralParseEstimate(
        n_total=len(claims),
        n_cached=n_cached,
        n_to_call=n_to_call,
        est_input_tokens=est_in,
        est_output_tokens=est_out,
        est_cost_usd=cost,
    )


def _default_openai_chat_fn(messages: list[dict[str, str]]) -> tuple[str, int, int]:
    """Lazily import and call OpenAI `gpt-4o-mini`; never invoked when `estimate_only=True`."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in environment or .env")
    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=PARSER_MODEL,
        temperature=0.0,
        max_tokens=220,
        response_format={"type": "json_object"},
        messages=messages,
    )
    content = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    return content, in_tok, out_tok


def parse_claims_neural(
    claims: Sequence[ClaimInput],
    cache: ClaimFrameCache,
    *,
    role_kb: UnifiedRoleKB | None = None,
    db_names: DrugBankNames | None = None,
    estimate_only: bool = False,
    max_spend_usd: float = 0.15,
    max_workers: int = 8,
    max_retries: int = 3,
    chat_fn: Callable[[list[dict[str, str]]], tuple[str, int, int]] | None = None,
) -> tuple[list[ParsedClaimFrame], NeuralParseEstimate]:
    """Parse claims with cached `gpt-4o-mini` (`frame_parse_v1`) and deterministic grounding.

    When `estimate_only=True`, guarantees ZERO OpenAI client instantiation and ZERO API calls,
    returning `(empty_list, estimate)`.
    """
    est = estimate_neural_parse_cost(claims, cache=cache)
    if estimate_only:
        return [], est
    if est.est_cost_usd > max_spend_usd:
        raise RuntimeError(
            f"Projected neural claim-frame parse spend ${est.est_cost_usd:.4f} exceeds "
            f"hard safety cap ${max_spend_usd:.2f}. Aborting before any API call."
        )

    caller = chat_fn or _default_openai_chat_fn

    def _run_one(claim: ClaimInput) -> NeuralParseRecord:
        ckey = make_frame_cache_key(claim.claim_id, claim.claim_text)
        cached = cache.get(ckey)
        if cached is not None:
            return cached

        messages = build_neural_parser_messages(claim)
        last_err = ""
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            try:
                raw_text, in_tok, out_tok = caller(messages)
                parsed_obj = parse_json_object(raw_text)
                validated = validate_neural_json(parsed_obj)
                latency = time.perf_counter() - t0
                cost = (in_tok / 1_000_000.0) * GPT4O_MINI_PRICE_IN_PER_1M + (
                    out_tok / 1_000_000.0
                ) * GPT4O_MINI_PRICE_OUT_PER_1M
                if validated is not None:
                    rec = NeuralParseRecord(
                        cache_key=ckey,
                        prompt_version=PARSER_PROMPT_VERSION,
                        claim_id=claim.claim_id,
                        raw_json=validated,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=cost,
                        latency_sec=latency,
                        failed=False,
                    )
                    cache.put(rec)
                    return rec
                last_err = f"invalid_json_schema: {raw_text[:120]}"
            except Exception as exc:
                last_err = repr(exc)
            if attempt + 1 < max_retries and chat_fn is None:
                time.sleep(0.5 * (2**attempt))

        # Never cache failed calls!
        return NeuralParseRecord(
            cache_key=ckey,
            prompt_version=PARSER_PROMPT_VERSION,
            claim_id=claim.claim_id,
            raw_json={},
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            latency_sec=0.0,
            failed=True,
        )

    records: dict[str, NeuralParseRecord] = {}
    if max_workers <= 1 or est.n_to_call <= 1:
        for c in claims:
            records[c.claim_id] = _run_one(c)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_run_one, c): c.claim_id for c in claims}
            for fut in as_completed(futs):
                cid = futs[fut]
                records[cid] = fut.result()

    frames: list[ParsedClaimFrame] = []
    for c in claims:
        rec = records[c.claim_id]
        if rec.failed:
            frames.append(
                ParsedClaimFrame(
                    claim_id=c.claim_id,
                    parser_mode="neural",
                    frame_kind="unparsed",
                    polarity=detect_claim_polarity(c.claim_text),
                    modality=detect_claim_modality(c.claim_text),
                    parse_confidence="low",
                    parse_notes="neural_parse_failed",
                )
            )
        else:
            frames.append(ground_neural_record(c, rec, role_kb=role_kb, db_names=db_names))

    return frames, est


# ---------------------------------------------------------------------------
# Hybrid Parser (`hybrid_parser`, §5.3)
# ---------------------------------------------------------------------------


def merge_hybrid_frame(
    rule_frame: ParsedClaimFrame,
    neural_frame: ParsedClaimFrame | None,
) -> ParsedClaimFrame:
    """Merge deterministic `rule_frame` and grounded `neural_frame` per §5.3 merge rules.

    1. Keep deterministic `rule_parser` core slots for specific/subfamily PK single-drug claims,
       allowing `neural_frame` only to fill missing potency or exclusivity paraphrases.
    2. Delegate `unparsed`, unresolved pair slots, or unresolved PD targets to grounded `neural_frame`.
    """
    if neural_frame is None:
        return replace(rule_frame, parser_mode="hybrid")

    total_cost = rule_frame.cost_usd + neural_frame.cost_usd
    total_lat = rule_frame.latency_sec + neural_frame.latency_sec

    # Case 1: Deterministic specific/subfamily PK single-drug claim -> preserve core rule slots!
    if (
        rule_frame.frame_kind == "single_drug_role"
        and rule_frame.target_domain == "pk"
        and rule_frame.target_specificity in ("specific", "subfamily")
        and rule_frame.drug_id
        and rule_frame.claimed_role
        and rule_frame.target_canonical
    ):
        pot = rule_frame.potency
        excl = rule_frame.exclusivity
        notes = rule_frame.parse_notes
        if (
            neural_frame.frame_kind == "single_drug_role"
            and neural_frame.drug_id == rule_frame.drug_id
            and neural_frame.claimed_role == rule_frame.claimed_role
        ):
            if not pot and neural_frame.potency and rule_frame.claimed_role in ("inhibitor", "inducer"):
                pot = neural_frame.potency
                notes += "+neural_pot"
            if not excl and neural_frame.exclusivity:
                excl = True
                notes += "+neural_excl"
        return replace(
            rule_frame,
            parser_mode="hybrid",
            potency=pot,
            exclusivity=excl,
            parse_notes=f"hybrid_rule_pk({notes})",
            latency_sec=total_lat,
            cost_usd=total_cost,
        )

    # Case 2: Rule resolved pair_pk completely -> keep rule, enrich named_target if missing
    if (
        rule_frame.frame_kind == "pair_pk"
        and rule_frame.perp_drug_id
        and rule_frame.victim_drug_id
        and rule_frame.effect_direction
    ):
        named_t = rule_frame.named_target_canonical or neural_frame.named_target_canonical
        return replace(
            rule_frame,
            parser_mode="hybrid",
            named_target_canonical=named_t,
            parse_notes=f"hybrid_rule_pair_pk({rule_frame.parse_notes})",
            latency_sec=total_lat,
            cost_usd=total_cost,
        )

    # Case 3: Rule left frame unparsed, or missed pair direction/PD relation, or missed specific PD target
    needs_neural = (
        rule_frame.frame_kind == "unparsed"
        or (rule_frame.frame_kind == "pair_pk" and not rule_frame.effect_direction)
        or (rule_frame.frame_kind == "pair_pd" and not rule_frame.pd_relation_kind)
        or (rule_frame.target_domain == "pd" and rule_frame.target_specificity != "specific")
    )
    if needs_neural and neural_frame.frame_kind != "unparsed":
        return replace(
            neural_frame,
            parser_mode="hybrid",
            parse_notes=f"hybrid_neural_fallback({neural_frame.parse_notes})",
            latency_sec=total_lat,
            cost_usd=total_cost,
        )

    return replace(
        rule_frame,
        parser_mode="hybrid",
        parse_notes=f"hybrid_rule_keep({rule_frame.parse_notes})",
        latency_sec=total_lat,
        cost_usd=total_cost,
    )


def parse_claim_hybrid(
    claim: ClaimInput,
    *,
    neural_frame: ParsedClaimFrame | None = None,
    role_kb: UnifiedRoleKB | None = None,
    db_names: DrugBankNames | None = None,
) -> ParsedClaimFrame:
    rule_frame = parse_claim_rule(claim, role_kb=role_kb, db_names=db_names)
    return merge_hybrid_frame(rule_frame, neural_frame)
