"""Controlled-vocabulary synonyms for the citation REFERENT check.

**What this is for, and only for.** `verdict._citation_names_referent` asks one question of a
quote: does it NAME the thing the slot asserts? Its primary rule is lexical -- the mention's
key word must appear in the quote -- and that rule rejects quotes that name the same concept in
different words:

    claim object "an anticholinergic agent"       quote "antimuscarinic"
    claim object "interleukin-23"                  quote "IL-23"
    claim object "platelet factor 4"               quote "PF4"

This module supplies the curated equivalences that rule cannot know. It is consulted ONLY after
the lexical rule has failed, and it can only ACCEPT a quote, never reject one -- so it cannot
make any existing citation unusable.

**Sources.** Both are curated by their maintainers; nothing here is learned or fuzzy.
- MeSH descriptors (NLM, public domain), ASCII release `d2025.bin`, from
  https://nlmpubs.nlm.nih.gov/projects/mesh/2025/asciimesh/ (`scripts/fetch_mesh.py`).
  Supplies drug classes, pharmacological actions, cytokines and physiological processes, with
  the tree that says which concept is NARROWER than which.
- HGNC complete set (already on disk for Component 3): symbol, aliases, previous symbols and
  names for every human gene, so a protein's symbol and name are interchangeable.

**The direction rule, which is the whole safety argument.** A quote naming a NARROWER concept
evidences a claim about a broader one ("antimuscarinic" for an anticholinergic claim: every
muscarinic antagonist is a cholinergic antagonist). Never the reverse: "H1-antihistamine" must
not evidence "first-generation antihistamine". Two mechanisms enforce it:
1. A claim's mention is mapped to a concept only through the descriptor's own name and its
   EQUIVALENT or RELATED entry terms -- never through an entry MeSH marks NARROWER (MeSH files
   "First Generation H1 Antagonists" as a narrower entry under "Histamine H1 Antagonists"; using
   it would silently widen the claim).
2. The quote may name the concept itself or any DESCENDANT in the tree, never an ancestor.

**`receptor` stays in every key.** Dropping it would let the ligand ("histamine") stand for its
receptor ("histamine receptor") -- the agonist/receptor conflation this project already hit.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

# Greek letters as they appear in pharmacology prose, spelled the way MeSH and HGNC spell them.
_GREEK = {"μ": "mu", "µ": "mu", "κ": "kappa", "δ": "delta", "α": "alpha", "β": "beta",
          "γ": "gamma"}

# Words that carry no identity of their own inside a class name: "Sympatholytic AGENTS",
# "anticonvulsant DRUGS". Removed from both sides of every comparison.
_FILLER = frozenset({"a", "an", "the", "agent", "drug", "of"})

# Trailing words a claim adds to a class it is really naming: "anticonvulsant PROPERTIES",
# "anti-inflammatory ACTIVITY". Tried as a second lookup only, after the full phrase misses.
# "release", "synthesis", "level", "production", "signaling"/"signalling" added 2026-10-03 (judge
# exam): "catecholamine release" names catecholamines being released, and the concept that a
# quote must name is Catecholamines -- of which dopamine and norepinephrine are narrower terms.
_TRAILING_HEADS = frozenset({"property", "activity", "effect", "action", "release", "synthesis",
                             "level", "production", "signaling", "signalling"})

# MeSH entry-term relation flags (the field position varies by record, so it is searched for).
_EQV, _NRW, _BRD, _REL = "EQV", "NRW", "BRD", "REL"


def stem(tok: str) -> str:
    """Plural-insensitive key. Deliberately crude and SYMMETRIC: both sides of every comparison
    go through it, so an imperfect stem ("pertussi") still compares equal to itself."""
    if len(tok) > 4:
        if tok.endswith("ies"):
            return tok[:-3] + "y"
        # "classes", "complexes", "patches" drop -es; "responses", "kinases", "doses" drop only
        # -s. A bare -ses rule turned "kinases" into "kinas", which then never matched "kinase"
        # (caught by test, 2026-10-03) -- and -ase words are every enzyme name in this corpus.
        if tok.endswith(("sses", "xes", "ches", "shes")):
            return tok[:-2]
        if tok.endswith("s") and not tok.endswith("ss"):
            return tok[:-1]
    return tok


def normalise(text: str) -> str:
    t = str(text or "").lower()
    for g, latin in _GREEK.items():
        t = t.replace(g, f" {latin} ")
    return t


def stems_of(text: str) -> list[str]:
    """Word stems of `text`, hyphens and punctuation treated as separators."""
    return [stem(w) for w in re.findall(r"[a-z0-9]+", normalise(text))]


def _key(text: str) -> frozenset:
    return frozenset(s for s in stems_of(text) if s not in _FILLER)


def _usable_term(key: frozenset, acronym: bool = False) -> bool:
    """A term too short to identify anything is never used as evidence: a lone "blocker" or
    "il" would accept half of all quotes. Gene symbols ("pf4", "erbb3") carry a digit, and an
    acronym the source itself writes in capitals ("SSRI") is a deliberate abbreviation."""
    if len(key) >= 2:
        return True
    if len(key) == 1:
        (tok,) = key
        return len(tok) >= 5 or (len(tok) >= 3 and (acronym or any(c.isdigit() for c in tok)))
    return False


def _is_acronym(term: str) -> bool:
    """"SSRI", "PF4", and the plural "SSRIs" that MeSH actually lists."""
    t = str(term).strip()
    if t.endswith("s") and len(t) > 3:
        t = t[:-1]
    return t.isupper() and t.isalnum()


class TermSynonyms:
    """Concept index: mention -> concept ids, concept -> acceptable quote terms."""

    def __init__(self) -> None:
        # key -> concept ids that the key IDENTIFIES (name, equivalent or related terms only)
        self._identifies: dict[frozenset, set[str]] = defaultdict(set)
        # concept id -> every term usable as evidence for it (incl. its narrower entry terms)
        self._terms: dict[str, set[frozenset]] = defaultdict(set)
        self._tree: dict[str, list[str]] = {}          # MeSH concept -> tree numbers
        self._by_tree: dict[str, str] = {}             # tree number -> MeSH concept
        self.sources: list[str] = []

    # --- building ---------------------------------------------------------------------------

    def add_concept(self, cid: str, identifying: list[str], evidence_only: list[str] = (),
                    tree_numbers: list[str] = ()) -> None:
        for term in identifying:
            k = _key(term)
            if _usable_term(k, _is_acronym(term)):
                self._identifies[k].add(cid)
                self._terms[cid].add(k)
        for term in evidence_only:
            k = _key(term)
            if _usable_term(k, _is_acronym(term)):
                self._terms[cid].add(k)
        if tree_numbers:
            self._tree[cid] = list(tree_numbers)
            for mn in tree_numbers:
                self._by_tree[mn] = cid

    @classmethod
    def from_files(cls, mesh_ascii: str | Path | None = None,
                   hgnc_tsv: str | Path | None = None) -> "TermSynonyms":
        s = cls()
        if mesh_ascii:
            s._load_mesh(Path(mesh_ascii))
            s.sources.append(f"mesh:{Path(mesh_ascii).name}")
        if hgnc_tsv:
            s._load_hgnc(Path(hgnc_tsv))
            s.sources.append(f"hgnc:{Path(hgnc_tsv).name}")
        return s

    def _load_mesh(self, path: Path) -> None:
        rec: dict = {}

        def flush():
            if rec.get("UI") and rec.get("MH"):
                ident = [rec["MH"]]
                narrower = []
                flagged: dict[frozenset, str] = {}
                for term, flag in rec.get("ENTRIES", []):
                    if flag:
                        flagged[_key(term)] = flag
                for term, flag in rec.get("ENTRIES", []):
                    # Unflagged entries are MeSH's word-order permutations of flagged ones
                    # ("Agents, Sympatholytic"); they inherit the flag of the same word set.
                    flag = flag or flagged.get(_key(term), _EQV)
                    if flag in (_EQV, _REL):
                        ident.append(term)
                    elif flag == _NRW:
                        narrower.append(term)
                    # BRD (broader) is never used: a broader term is not evidence for a
                    # narrower concept.
                self.add_concept(f"mesh:{rec['UI']}", ident, narrower, rec.get("MN", []))

        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if line == "*NEWRECORD":
                    flush()
                    rec = {}
                    continue
                if " = " not in line:
                    continue
                field, value = line.split(" = ", 1)
                if field == "MH":
                    rec["MH"] = value
                elif field == "UI":
                    rec["UI"] = value
                elif field == "MN":
                    rec.setdefault("MN", []).append(value)
                elif field in ("ENTRY", "PRINT ENTRY"):
                    parts = value.split("|")
                    flag = next((p for p in parts[1:] if p in (_EQV, _NRW, _BRD, _REL)), "")
                    rec.setdefault("ENTRIES", []).append((parts[0], flag))
            flush()

    def _load_hgnc(self, path: Path) -> None:
        with path.open(encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\n").split("\t")
            col = {name: i for i, name in enumerate(header)}
            for line in f:
                row = line.rstrip("\n").split("\t")
                if len(row) < len(header) or row[col["status"]] != "Approved":
                    continue
                terms = [row[col["symbol"]], row[col["name"]]]
                for c in ("alias_symbol", "alias_name", "prev_symbol", "prev_name"):
                    v = row[col[c]].strip().strip('"')
                    if v:
                        terms.extend(t.strip() for t in v.split("|") if t.strip())
                self.add_concept(f"hgnc:{row[col['hgnc_id']]}", terms)

    # --- querying ---------------------------------------------------------------------------

    def concepts_for(self, mention: str) -> set[str]:
        """Concepts a claim's mention IDENTIFIES. Ambiguous HGNC aliases (one alias, several
        genes) identify nothing: guessing which gene was meant is not a curated equivalence."""
        k = _key(mention)
        found = set(self._identifies.get(k, ()))
        if not found:
            trimmed = frozenset(t for t in k if t not in _TRAILING_HEADS)
            if trimmed != k and _usable_term(trimmed):
                found = set(self._identifies.get(trimmed, ()))
        genes = {c for c in found if c.startswith("hgnc:")}
        if len(genes) > 1:
            found -= genes
        return found

    def _descendants(self, cid: str) -> set[str]:
        out = {cid}
        for mn in self._tree.get(cid, ()):
            prefix = mn + "."
            out.update(c for t, c in self._by_tree.items() if t.startswith(prefix))
        return out

    @lru_cache(maxsize=4096)
    def evidence_terms(self, mention: str) -> frozenset:
        """Every term a quote may use to name `mention`: its concepts' terms and those of every
        narrower concept beneath them in the MeSH tree."""
        terms: set[frozenset] = set()
        for cid in self.concepts_for(mention):
            for d in self._descendants(cid):
                terms.update(self._terms.get(d, ()))
        return frozenset(terms)

    def quote_names(self, quote: str, mention: str) -> bool:
        """True if `quote` names `mention`'s concept, or a narrower one, by a curated term."""
        q = set(stems_of(quote))
        return any(term <= q for term in self.evidence_terms(mention))

    def __hash__(self) -> int:  # lru_cache on a method needs a hashable instance
        return id(self)
