"""The evidence store: DDInter narratives, sentence-split, versioned, immutable.

`docs/C2_REBUILD_IMPLEMENTATION_PLAN.md` §6.3 / §11 step 5.

**Why sentences and not records.** A DDInter record is a paragraph covering mechanism,
consequence, dose-dependence and clinical advice at once. A verdict must quote the span that
actually carries the claim, not gesture at a paragraph that happens to contain it -- the
plan's §5 principle 6 ("every affirmative verdict carries an immutable citation with offsets;
uncitable => not supported") is unimplementable at record granularity.

**Why the store is regenerable and therefore lives in `data/processed/`.** Unlike the Component 3
link cache -- which archives a billed, NON-deterministic LLM call and is consequently a citable
artifact that must be committed -- this store is a pure deterministic transform of a file we
already hold. Rebuilding it reproduces it byte-for-byte. It is exactly what `.gitignore`'s
"regenerable" rule is for, and treating the two the same way would be cargo-culting.

**What a record may and may not license** (§6.3):
  - a record whose two PARTICIPANTS are the claim's drug pair  -> E1 evidence
  - a record involving the claimed drug whose text names the claimed target -> **E2-candidate**,
    which is a retrieval hit and NOT evidence until a judge confirms the sentence asserts the
    claim about *that* drug. The distinction is not pedantry: a Quetiapine/CYP3A4 claim
    retrieves an *abametapir* record that merely lists CYP3A4 substrates (§2.1).

**Offsets are into the ORIGINAL narrative**, not into the sentence, so a citation can always be
resolved back to the source text a human would read.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

STORE_VERSION = 1

SECTION_INTERACTION = "interaction"
SECTION_MANAGEMENT = "management"

# Abbreviations that end in a period and do NOT end a sentence. Without these a naive split
# shatters real biomedical prose: "e.g. CYP3A4 inhibitors" and "approx. 2-fold" would each
# become two fragments, and a fragment cannot support a claim it no longer contains.
_ABBREV = [
    "e.g", "i.e", "etc", "vs", "approx", "ca", "cf", "Dr", "Inc", "Ltd", "St", "No",
    "Fig", "Ref", "Eq", "min", "max", "hr", "hrs", "wk", "mo", "yr", "mg", "mcg", "kg",
    "mL", "dL", "mmol", "µg", "sec", "wt", "conc", "admin", "resp", "pt", "pts",
]
_ABBREV_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in _ABBREV) + r")\.\s", re.IGNORECASE)
_PLACEHOLDER = "\x00"

# Split after . ! ? when followed by whitespace and a capital/digit. Requiring the next
# character to look like a sentence start avoids splitting decimals ("2.5-fold") and
# enumerations that a bare [.!?]\s+ rule would break.
_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

MIN_SENTENCE_CHARS = 12  # below this a "sentence" is a fragment and cannot carry a claim


@dataclass(frozen=True)
class EvidenceRecord:
    """One citable sentence. `record_id` is stable across rebuilds -- it is derived from the
    source row id and the sentence index, never from a hash of mutable text -- so a verdict
    stored today still resolves after the store is regenerated."""

    record_id: str
    source: str
    source_version: str
    drug_1: str
    drug_2: str
    severity: str | None
    mechanism: str | None
    section: str
    sentence: str
    char_start: int
    char_end: int
    sent_index: int


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """(sentence, start, end) with offsets into `text`.

    Abbreviations are masked before splitting and restored after, so offsets stay exact --
    the masking must be length-preserving for that to hold, which is why a single-character
    placeholder replaces the period rather than the whole token."""
    if not text:
        return []
    masked = _ABBREV_RE.sub(lambda m: f"{m.group(1)}{_PLACEHOLDER} ", text)
    out: list[tuple[str, int, int]] = []
    pos = 0
    for part in _SENT_END.split(masked):
        if not part:
            continue
        start = masked.index(part, pos)
        end = start + len(part)
        pos = end
        restored = part.replace(_PLACEHOLDER, ".").strip()
        if len(restored) >= MIN_SENTENCE_CHARS:
            # Offsets are into the ORIGINAL string; masking preserved length, so they align.
            out.append((restored, start, end))
    return out


def _norm(s) -> str:
    return str(s).strip().lower()


def source_version(path: str | Path) -> str:
    """Size+mtime fingerprint of the source file. Deliberately not a content hash: the DDInter
    dump is 818 MB and hashing it on every store load would cost more than the load itself,
    while size+mtime is sufficient to detect the swap this guards against."""
    p = Path(path)
    st = p.stat()
    return hashlib.sha256(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:16]


def build_store(ddinter_csv: str | Path, out_path: str | Path, limit: int | None = None) -> pd.DataFrame:
    """Sentence-split every DDInter narrative into an immutable, versioned parquet store.

    Both `interaction` and `management` are indexed, tagged by `section`: §6.3 has E1 licensing
    "pair interaction, severity, management", and a management sentence is the only evidence
    that can adjudicate a management claim."""
    version = source_version(ddinter_csv)
    df = pd.read_csv(ddinter_csv, dtype=str, engine="python", on_bad_lines="warn",
                     usecols=["interact_id", "drug_1", "drug_2", "severity", "mechanism",
                              "interaction", "management"])
    if limit:
        df = df.head(limit)

    rows = []
    for r in df.itertuples(index=False):
        for section in (SECTION_INTERACTION, SECTION_MANAGEMENT):
            raw = getattr(r, section)
            if raw is None or (isinstance(raw, float)) or str(raw).strip() in ("", "nan", "None"):
                continue
            for i, (sent, start, end) in enumerate(split_sentences(str(raw))):
                rows.append({
                    "record_id": f"ddinter:{r.interact_id}:{section}:{i}",
                    "source": "ddinter",
                    "source_version": version,
                    "drug_1": _norm(r.drug_1),
                    "drug_2": _norm(r.drug_2),
                    "severity": r.severity,
                    "mechanism": r.mechanism,
                    "section": section,
                    "sentence": sent,
                    "char_start": start,
                    "char_end": end,
                    "sent_index": i,
                })
    store = pd.DataFrame(rows)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    store.to_parquet(out, index=False)
    return store


class EvidenceStore:
    """Loaded store plus the two deterministic indexes retrieval needs before any scoring.

    Both indexes are exact-match on normalised drug names -- the crosswalk (§11 step 4) is a
    separate stage and must not be smuggled in here, or a crosswalk error would become
    indistinguishable from a retrieval error."""

    def __init__(self, store: pd.DataFrame):
        self.df = store.reset_index(drop=True)
        self.version = str(self.df.source_version.iloc[0]) if len(self.df) else ""
        self._pair: dict[frozenset, list[int]] = {}
        self._drug: dict[str, list[int]] = {}
        for i, (a, b) in enumerate(zip(self.df.drug_1, self.df.drug_2)):
            self._pair.setdefault(frozenset((a, b)), []).append(i)
            self._drug.setdefault(a, []).append(i)
            self._drug.setdefault(b, []).append(i)

    @classmethod
    def load(cls, path: str | Path) -> "EvidenceStore":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"No evidence store at {p} -- run scripts/build_evidence_store.py first. "
                "The store is regenerable (a deterministic transform of the DDInter dump), "
                "which is why it is not committed."
            )
        return cls(pd.read_parquet(p))

    def records_for_pair(self, drug_a: str, drug_b: str) -> pd.DataFrame:
        """E1 candidates: records whose two PARTICIPANTS are exactly this pair."""
        idx = self._pair.get(frozenset((_norm(drug_a), _norm(drug_b))), [])
        return self.df.iloc[idx]

    def records_for_drug(self, drug: str) -> pd.DataFrame:
        """E2-candidate pool: every record this drug participates in. Naming the drug is
        necessary but NOT sufficient -- the sentence must also name the target and assert the
        action, which only adjudication can establish."""
        return self.df.iloc[self._drug.get(_norm(drug), [])]

    def knows_drug(self, drug: str) -> bool:
        """Whether DDInter curates this drug at all. Distinguishes 'no record for this pair'
        from 'never heard of these drugs' -- the basis for `CURATED_SOURCE_SILENT`, which is
        source-availability metadata and never evidence (§7.4)."""
        return _norm(drug) in self._drug

    def stats(self) -> dict:
        return {
            "sentences": len(self.df),
            "distinct_pairs": len(self._pair),
            "distinct_drugs": len(self._drug),
            "version": self.version,
            "by_section": self.df.section.value_counts().to_dict() if len(self.df) else {},
        }
