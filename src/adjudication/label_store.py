"""FDA drug-label interaction sentences as a second PAIR-evidence source (tier E1b).

Source: "A Current Drug-drug Interaction Dataset Derived from FDA 2026 DailyMed Drug Labels"
(Zenodo record 21597970, CC-BY 4.0, published 2026-07-26): 399,021 rows extracted
deterministically from the Drug Interactions sections of DailyMed human prescription labels,
each traceable to its SPL archive, XML entry and source interaction id.

**The raw table is not usable as evidence, and that was measured before anything was built.**
A 50-item random sample of its distinct (pair, sentence) items, read one by one
(`data/gold/dailymed_precision_sample_v1.csv`), found only 16 relevant to the pair they are
filed under. The failure modes are systematic, not noise:
- SELF-PAIRS (14/50): the label's own drug filed as its own partner ("ATORVASTATIN CALCIUM" x
  "ATORVASTATIN"), because a sentence that names the label drug matched it as a mention.
- COMBINATION PRODUCTS: a sentence from Tekturna HCT's label about aliskiren + furosemide is
  filed under HYDROCHLOROTHIAZIDE, the product's other ingredient.
- NAME RESOLUTION: "MMF" (mycophenolate mofetil) -> monomethyl fumarate; "opioids" -> the
  pesticide methamidophos; "serotonin syndrome" -> the molecule serotonin.
- 399,021 rows are only 19,378 distinct sentences: one label text repeated across generic
  manufacturers. Undeduplicated, one sentence would look like dozens of independent sources.

**So a row enters the store only if ALL of these hold** (each counted in the build audit):
1. both drugs resolve to a DrugBank id by exact name or synonym (salt words stripped);
2. they are different drugs (no self-pairs);
3. both carry an ATC code in the dataset's own inventory (removes serotonin, phosphate ion,
   methamidophos -- real molecules, not co-administered drugs);
4. **the sentence itself names BOTH drugs** by a DrugBank name or synonym. This is what removes
   the name-resolution errors: a wrongly-resolved molecule is not what the sentence says.
5. **the label is a single-ingredient product** (added after the second check below);
6. neither drug's name contains the other's ("calcium acetate" x "acetate" is one product),
   and neither drug is a bare salt/ion ("calcium" from "rosuvastatin calcium" or "calcium
   channel blockers");
7. the sentence does not open with "Example(s)". Labels lay interactions out as TABLES, and the
   sentence splitter glues one row's example list onto the NEXT row's text: "Examples:
   ketoconazole, clarithromycin, ritonavir ... CYP3A4 Inducers Clinical Impact: ... can decrease
   the plasma concentration of oxycodone" files ritonavir, an INHIBITOR, under a statement about
   INDUCERS -- the opposite direction, the worst error evidence can carry;
8. the sentence does not quote a numbered table ("Table 2: Examples of CYP450 Interactions with
   Warfarin ... Inhibitors Inducers ..."). Flattened to text, a table's columns run together,
   so whether a listed drug is an inhibitor or an inducer is no longer readable from the words.
   **A precaution, not a measured error**: the 7 such items in the fourth sample were all
   relevant -- but a judge cannot reliably read DIRECTION from them, and direction is what
   this auditor exists to check. It costs recall knowingly.
Then rows are deduplicated on (pair, sentence), keeping the count of labels carrying it.

**Measured, 2026-10-03.** Filters 1-4 raised relevance on a fresh 50-item sample of the store
from 16/50 to 43/50 (37 clearly, 6 from table/list fragments). Of the 7 still wrong, FIVE were
combination products, and rule 4 cannot catch them because the product's own name contains both
ingredients: the "hydrocodone bitartrate and ibuprofen" label's sentence about muscle relaxants
was filed as an ibuprofen-hydrocodone interaction. Rules 5 and 6 were added for exactly these,
and precision re-measured on a THIRD, fresh sample. That sample found two NEW systematic
errors (rules 6b and 7: bare salts, and table rows bleeding into the next sentence -- 3 of them
with the direction reversed); both were fixed and precision measured once more on a FOURTH
fresh sample. Every labelled item: `data/gold/label_store_precision_v1.csv`; the numbers:
`scripts/diagnostics/label_store_precision.py`.

Rule 4 is also what the judge's referent check will demand of a citation, so the store never
offers a sentence that could not, in principle, be cited for this pair. The cost is recall:
sentences naming the label drug only by brand ("ZYTIGA") are dropped.

The store has the same columns as the DDInter `EvidenceStore`, keyed on normalised DrugBank
common names, so the existing class loads it and E1b retrieval reuses the E1 machinery.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

SOURCE = "dailymed_ddi_2026"

# Salt/hydrate words removed before name matching: "ATORVASTATIN CALCIUM" is atorvastatin.
_SALT_WORDS = frozenset("""
hydrochloride hcl dihydrochloride sodium disodium potassium calcium magnesium zinc lithium
sulfate sulphate bisulfate phosphate diphosphate maleate tartrate bitartrate fumarate
hemifumarate mesylate dimesylate besylate succinate acetate citrate bromide hydrobromide
chloride iodide nitrate lactate gluconate hyclate monohydrate dihydrate trihydrate
hemihydrate anhydrous tosylate napsylate pamoate embonate stearate palmitate propionate
valerate dipropionate xinafoate trifenatate ethanolamine meglumine tromethamine olamine
""".split())


# Salts and ions the name resolver can mistake for a co-administered drug (rule 6).
_BARE_IONS = _SALT_WORDS | frozenset({"calcium", "sodium", "potassium", "magnesium", "zinc",
                                      "iron", "acetate", "citrate", "chloride", "phosphate"})


_WORD = re.compile(r"[a-z0-9]+")


def norm(s) -> str:
    """Identical to `evidence_store._norm`, so both stores key the same way."""
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def strip_salt(name: str) -> str:
    words = [w for w in re.split(r"[\s,]+", norm(name)) if w]
    kept = [w for w in words if w not in _SALT_WORDS]
    return " ".join(kept) if kept else " ".join(words)


class DrugBankNames:
    """Exact name/synonym -> DrugBank id, from the DrugBank open vocabulary already on disk.
    A name that maps to more than one id is dropped: guessing between them is not a lookup."""

    def __init__(self, vocab_csv: str | Path):
        v = pd.read_csv(vocab_csv, dtype=str).fillna("")
        exact: dict[str, set] = {}
        stripped: dict[str, set] = {}
        self.common: dict[str, str] = {}
        self.names: dict[str, set] = {}
        for r in v.itertuples(index=False):
            dbid, common = r[0], r[2]
            names = {common} | {s.strip() for s in r[5].split("|") if s.strip()}
            self.common[dbid] = common
            for n in names:
                exact.setdefault(norm(n), set()).add(dbid)
                stripped.setdefault(strip_salt(n), set()).add(dbid)
            keys = {norm(n) for n in names} | {strip_salt(n) for n in names}
            self.names[dbid] = {k for k in keys if k}
        # **Exact names outrank salt-stripped ones (fixed 2026-10-03).** A single index over both
        # let a salt entry's stripped synonym collide with its parent -- "simvastatin acetate"
        # (a synonym of Acetyl simvastatin) stripped to "simvastatin" -- and a collision dropped
        # BOTH, so Simvastatin, Curcumin and others resolved to nothing at all.
        self._exact = {k: next(iter(ids)) for k, ids in exact.items() if k and len(ids) == 1}
        self._stripped = {k: next(iter(ids)) for k, ids in stripped.items()
                          if k and len(ids) == 1 and k not in exact}
        # Every exact name -> its ids, and a word index over them, for `_longer_names`.
        self._owners = exact
        self._by_word: dict[str, set] = {}
        for k in exact:
            for w in set(_WORD.findall(k)):
                self._by_word.setdefault(w, set()).add(k)
        self._longer_cache: dict[tuple, list] = {}

    def _longer_names(self, name: str, dbid: str) -> list[str]:
        """Names of OTHER drugs that contain `name` as whole words ("ethinyl estradiol" for
        "estradiol"). Found through the word index, so no full scan per name."""
        key = (name, dbid)
        if key not in self._longer_cache:
            words = set(_WORD.findall(name))
            pool = set.intersection(*(self._by_word.get(w, set()) for w in words)) if words else set()
            pat = re.compile(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])")
            # A salt form ("warfarin sodium") is the same drug written longer, never a different
            # one, even where the vocabulary files it under its own id.
            self._longer_cache[key] = sorted(
                (m for m in pool if len(m) > len(name) and pat.search(m)
                 and dbid not in self._owners.get(m, ()) and strip_salt(m) != name),
                key=len, reverse=True)
        return self._longer_cache[key]

    def resolve(self, *candidates) -> str | None:
        """Exact name, then the salt-stripped query against exact names ("ATORVASTATIN CALCIUM"
        -> Atorvastatin), then salt-stripped names. Each stage only on a unique match."""
        for c in candidates:
            if not isinstance(c, str) or not c.strip():
                continue
            for k, index in ((norm(c), self._exact), (strip_salt(c), self._exact),
                             (strip_salt(c), self._stripped)):
                if k in index:
                    return index[k]
        return None

    def named_in(self, dbid: str, sentence: str) -> bool:
        """Does the sentence name this drug by a DrugBank name or synonym? Names under five
        characters are skipped: short synonyms are abbreviations ("MMF") that are exactly the
        resolution errors this check exists to catch.

        **A name inside a longer name of a DIFFERENT drug does not count (2026-10-03).** "ethinyl
        estradiol" names ethinylestradiol, not estradiol -- they are different drugs -- yet the
        whole-word match found "estradiol" in it. On a 25-item check of the items the name-
        resolution fix added, 6 were exactly this. Longer names are blanked out before searching."""
        s = norm(sentence)
        for n in self.names.get(dbid, ()):
            if len(n) < 5:
                continue
            pat = rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])"
            if not re.search(pat, s):
                continue
            t = s
            for longer in self._longer_names(n, dbid):
                t = re.sub(rf"(?<![a-z0-9]){re.escape(longer)}(?![a-z0-9])", " ", t)
            if re.search(pat, t):
                return True
        return False


def _version(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def build_label_store(ddi_csv: str | Path, atc_lookup_csv: str | Path, vocab_csv: str | Path,
                      out_path: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Filter, deduplicate and key the DailyMed table. Returns (store, audit counts)."""
    ddi_csv = Path(ddi_csv)
    cols = ["source_interaction_id", "drug1_ingredient", "drug2_ingredient", "drug_1", "drug_2",
            "drug1_standardized_name", "drug2_standardized_name", "drug1_cid", "drug2_cid",
            "interaction_label", "sentence", "section", "zip_file", "zip_entry",
            "combo_expanded_flag", "drug_1_active_ingredient_count"]
    d = pd.read_csv(ddi_csv, dtype=str, usecols=cols).fillna("")
    audit = {"rows_in": len(d)}

    with_atc = set(pd.read_csv(atc_lookup_csv, dtype=str).dropna(subset=["atc_codes"])
                   .pubchem_cid.astype(str))
    names = DrugBankNames(vocab_csv)

    # Resolve each distinct name tuple once; the table repeats them hundreds of times.
    def resolver(a, b, c):
        cache: dict = {}

        def f(row):
            key = (row[a], row[b], row[c])
            if key not in cache:
                cache[key] = names.resolve(*key)
            return cache[key]
        return f
    d["db1"] = d.apply(resolver("drug1_ingredient", "drug1_standardized_name", "drug_1"), axis=1)
    d["db2"] = d.apply(resolver("drug2_ingredient", "drug2_standardized_name", "drug_2"), axis=1)

    d = d[d.db1.notna() & d.db2.notna()]
    audit["both_resolve_to_drugbank"] = len(d)
    d = d[d.db1 != d.db2]
    audit["not_self_pair"] = len(d)
    d = d[d.drug1_cid.isin(with_atc) & d.drug2_cid.isin(with_atc)]
    audit["both_have_atc"] = len(d)
    # A combination product's label speaks for several ingredients at once, so the dataset's
    # attribution of a sentence to ONE of them is unreliable (rule 5).
    n_ingr = pd.to_numeric(d.drug_1_active_ingredient_count, errors="coerce").fillna(0)
    d = d[(d.combo_expanded_flag != "yes") & (n_ingr <= 1)]
    audit["single_ingredient_label"] = len(d)

    # Collapse label copies first: the name check runs once per distinct item, not per row.
    # Rule 6: one drug's name inside the other's is one product, not two drugs.
    c1 = d.db1.map(lambda x: norm(names.common[x]))
    c2 = d.db2.map(lambda x: norm(names.common[x]))
    d = d[[not (a in b or b in a) and a not in _BARE_IONS and b not in _BARE_IONS
           for a, b in zip(c1, c2)]]
    audit["names_not_nested"] = len(d)
    # Rule 7: a table row's example list glued onto the next row's text.
    d = d[~d.sentence.str.match(r"^\W*examples?\b", case=False)]
    audit["not_table_row_bleed"] = len(d)
    # Rule 8: a flattened numbered table cannot carry direction.
    d = d[~d.sentence.str.contains(r"\bTable\s+\d+", case=False, regex=True)]
    audit["not_numbered_table"] = len(d)
    d["pair"] = [tuple(sorted(p)) for p in zip(d.db1, d.db2)]
    n_labels = d.groupby(["pair", "sentence"]).size().rename("n_label_rows")
    d = d.drop_duplicates(["pair", "sentence"]).join(n_labels, on=["pair", "sentence"])
    audit["distinct_pair_sentence"] = len(d)
    keep = [names.named_in(a, s) and names.named_in(b, s)
            for a, b, s in zip(d.db1, d.db2, d.sentence)]
    d = d[keep]
    audit["sentence_names_both"] = len(d)

    store = pd.DataFrame({
        "record_id": "dailymed:" + d.source_interaction_id,
        "source": SOURCE,
        "source_version": _version(ddi_csv),
        "drug_1": [norm(names.common[x]) for x in d.db1],
        "drug_2": [norm(names.common[x]) for x in d.db2],
        "drugbank_1": d.db1.values, "drugbank_2": d.db2.values,
        "severity": None,
        # The dataset's own derived label. Metadata only -- it is wrong on some rows (a
        # levodopa/isoniazid efficacy sentence is labelled decrease_bleeding_risk) and is never
        # shown to the judge.
        "mechanism": d.interaction_label.values,
        "section": d.section.values,
        "sentence": d.sentence.values,
        "char_start": 0,
        "char_end": d.sentence.str.len().values,
        "sent_index": 0,
        "zip_file": d.zip_file.values, "zip_entry": d.zip_entry.values,
        "n_label_rows": d.n_label_rows.values,
    }).reset_index(drop=True)
    audit["distinct_pairs"] = int(store[["drug_1", "drug_2"]].apply(frozenset, axis=1).nunique())
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        store.to_parquet(out_path, index=False)
    return store, audit
