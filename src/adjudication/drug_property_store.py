"""The drug-profile store: each drug's OWN curated description, sentence-split and citable.

Evidence tier E5. Companion to `evidence_store.py`, which holds DDInter.

**Why a second store exists.** DDInter is a PAIR resource -- every record is "drug A with drug
B". So it can never settle a claim about one drug's own properties: "Prifinium is an
anticholinergic agent", "Ustekinumab targets interleukin-23", "Imidapril leads to vasodilation".
The gate used to file those as having "no source that could check it". They had no source this
pipeline owned; they did not lack one. A hand reading of the 242 claims the gate rejected found
106 single-drug claims of exactly this kind (`data/gold/lost_claim_taxonomy_v1.csv`), and among
them the generator's clearest errors -- "Epirizole is an SSRI" when the curated record says
*"Epirizole is an oral nonsteroidal anti-inflammatory drug (NSAID)"*.

**Source: PrimeKG's `drug_features` table**, from the same Harvard Dataverse release as the graph
already in use (doi:10.7910/DVN/IXA7BM, file `drug_features.tab`, CC0). 7,957 drugs with
DrugBank-derived prose: description, mechanism of action, pharmacodynamics, category, ATC group,
half-life and protein binding. Its decisive property is the key: `node_index`, PrimeKG's own node
id, which joins to the DrugBank id our linker already resolves. **No name crosswalk is needed**,
and a name crosswalk is the weakest link of every external drug database.

**What a record may license.** A profile sentence is about its drug BY CONSTRUCTION -- the record
is keyed on the drug's identity, the same way a DDInter pair record is keyed on the pair. So the
drug's identity is established by the key, not by whether the sentence happens to repeat the
name (many do not: *"A humanized monoclonal antibody directed against sphingosine 1-phosphate"*
is Sonepcizumab's description). Every OTHER slot still needs a verbatim quote, as everywhere else.

**Text cleaning, and what offsets point into.** Fields carry HTML (`<sub>2</sub>`) and entities.
Tags are stripped and entities unescaped before splitting, so offsets are into the CLEANED field
text, which is stored on each record as `field_text` -- a citation therefore always resolves
against text that is actually kept, never against a raw string the reader would have to clean
the same way. Cleaning is deterministic, so a rebuild reproduces it byte for byte.

Regenerable, so gitignored (like the DDInter store): a deterministic transform of a file we hold.
"""

import html
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.adjudication.evidence_store import _norm, source_version, split_sentences

STORE_VERSION = 1
SOURCE_NAME = "primekg_drug_features"

# Fields in the order a reader would want them. `molecular_weight`, `tpsa`, `clogp`, `state`,
# `group` and `pathway` are dropped: numbers and bare labels are not sentences anyone can quote
# for a claim, and a near-empty "sentence" only dilutes retrieval.
PROFILE_FIELDS = ("description", "mechanism_of_action", "pharmacodynamics", "category",
                  "atc_4", "half_life", "protein_binding", "indication")

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean_field(raw) -> str:
    """Strip markup and collapse whitespace. Returns "" for missing values.

    **Removes; never inserts.** PrimeKG's atc_4 template reads "The chemical and functional
    group of  is ace inhibitors" with the drug's name missing. It is tempting to repair that to
    "...group of this drug is...", and wrong: a judge could then quote words the source never
    wrote, and a verbatim citation would cite our edit. The broken template is kept as written;
    the drug's identity comes from the record key, not from this text."""
    if raw is None or (isinstance(raw, float) and raw != raw):
        return ""
    s = html.unescape(_TAG.sub("", str(raw)))
    return _WS.sub(" ", s).strip()


@dataclass(frozen=True)
class ProfileRecord:
    """One citable profile sentence. `record_id` is stable across rebuilds: it is derived from
    the drug's DrugBank id, the field and the sentence index, never from the text."""

    record_id: str
    drug_id: str
    drug_name: str
    field: str
    sentence: str
    char_start: int
    char_end: int


CHEMBL_FIELD = "chembl_mechanism"


def _chembl_gap_fill(chembl_csv: str | Path, feats: pd.DataFrame, rows: list[dict]) -> list[dict]:
    """ChEMBL's curated one-line mechanisms, for drugs whose PrimeKG profile has NO mechanism text.

    **Gap-fill only, and deliberately.** Gremubamab's profile says only that it is "under
    investigation in a clinical trial", so no claim about its target could ever be checked;
    ChEMBL curates "Low calcium response locus protein V inhibitor" (PcrV). Adding ChEMBL lines
    for EVERY drug would instead reshuffle which 8 sentences existing profile claims retrieve,
    turning cached judgements into misses and re-billing claims whose evidence did not change.

    Each line is quoted verbatim from `data/snapshots/` (`scripts/fetch_chembl_mechanisms.py`),
    keyed on the DrugBank id the snapshot records -- never on a name. Drugs outside PrimeKG's drug
    nodes are skipped: the linker can only ever resolve to a PrimeKG node."""
    has_mech = {r["drug_id"] for r in rows if r["field"] == "mechanism_of_action"}
    names = dict(zip(feats.x_id, feats.x_name))
    snap = pd.read_csv(chembl_csv, dtype=str).dropna(subset=["mechanism_of_action"])
    out = []
    for r in snap.itertuples(index=False):
        if r.drugbank_id in has_mech or r.drugbank_id not in names:
            continue
        text = clean_field(r.mechanism_of_action)
        out.append({
            "record_id": f"chembl:{r.mec_id}:{r.drugbank_id}",
            "source": "chembl",
            "source_version": r.chembl_release,
            "drug_id": r.drugbank_id,
            "drug_name": _norm(names[r.drugbank_id]),
            "field": CHEMBL_FIELD,
            "sentence": text,
            "char_start": 0,
            "char_end": len(text),
            "sent_index": 0,
            "field_text": text,
        })
    return out


def build_profile_store(features_csv: str | Path, kg_csv: str | Path,
                        out_path: str | Path, chembl_csv: str | Path | None = None) -> pd.DataFrame:
    """Sentence-split every profile field into an immutable, versioned parquet store.

    `node_index` is joined to the DrugBank id through `kg.csv`'s own (`x_index`, `x_id`) columns,
    so the join uses PrimeKG's ids end to end. `chembl_csv` adds ChEMBL mechanisms as a gap-fill
    (`_chembl_gap_fill`); omitted, the store is exactly the PrimeKG-only one."""
    version = source_version(features_csv)
    feats = pd.read_csv(features_csv, dtype=str)
    kg = pd.read_csv(kg_csv, usecols=["x_index", "x_id", "x_type", "x_name"], dtype=str)
    nodes = (kg[kg.x_type == "drug"].drop_duplicates("x_index")
             [["x_index", "x_id", "x_name"]])
    feats = feats.merge(nodes, left_on="node_index", right_on="x_index", how="inner")

    rows = []
    for r in feats.itertuples(index=False):
        for fld in PROFILE_FIELDS:
            text = clean_field(getattr(r, fld, None))
            if not text:
                continue
            for i, (sent, start, end) in enumerate(split_sentences(text)):
                rows.append({
                    "record_id": f"primekg_df:{r.x_id}:{fld}:{i}",
                    "source": SOURCE_NAME,
                    "source_version": version,
                    "drug_id": r.x_id,
                    "drug_name": _norm(r.x_name),
                    "field": fld,
                    "sentence": sent,
                    "char_start": start,
                    "char_end": end,
                    "sent_index": i,
                    "field_text": text,
                })
    if chembl_csv is not None:
        rows.extend(_chembl_gap_fill(chembl_csv, feats, rows))
    store = pd.DataFrame(rows)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    store.to_parquet(out, index=False)
    return store


class DrugPropertyStore:
    """Loaded profile store, indexed by DrugBank id and by normalised drug name."""

    def __init__(self, store: pd.DataFrame):
        self.df = store.reset_index(drop=True)
        # Every source's version, so a store that gained a ChEMBL gap-fill is distinguishable
        # from one that did not.
        self.version = "+".join(sorted(self.df.source_version.astype(str).unique())) \
            if len(self.df) else ""
        self._by_id: dict[str, list[int]] = {}
        self._by_name: dict[str, list[int]] = {}
        for i, (d, n) in enumerate(zip(self.df.drug_id, self.df.drug_name)):
            self._by_id.setdefault(str(d), []).append(i)
            self._by_name.setdefault(str(n), []).append(i)

    @classmethod
    def load(cls, path: str | Path) -> "DrugPropertyStore":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"No drug-profile store at {p} -- run scripts/build_drug_property_store.py "
                "first. It is regenerable from PrimeKG's drug_features table, which is why it is "
                "not committed."
            )
        return cls(pd.read_parquet(p))

    def records_for_drug(self, drug_id: str | None, drug_name: str | None = None) -> pd.DataFrame:
        """A drug's profile sentences. Keyed on the linked DrugBank id; the name is a fallback
        only, used when a caller has no id. Never fuzzy: a near-miss name would hand one drug's
        profile to another, which is exactly the misattribution this tier must not make."""
        idx = self._by_id.get(str(drug_id), []) if drug_id else []
        if not idx and drug_name:
            idx = self._by_name.get(_norm(drug_name), [])
        return self.df.iloc[idx]

    def knows_drug(self, drug_id: str | None) -> bool:
        return bool(drug_id) and str(drug_id) in self._by_id

    def stats(self) -> dict:
        return {
            "sentences": len(self.df),
            "drugs": len(self._by_id),
            "version": self.version,
            "by_field": self.df.field.value_counts().to_dict() if len(self.df) else {},
        }
