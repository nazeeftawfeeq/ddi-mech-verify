"""PrimeKG as EVIDENCE: what a typed edge can and cannot license.

`docs/C2_REBUILD_IMPLEMENTATION_PLAN.md` §6.3, tiers E3 and E4.

**Read the boundary carefully, because the loose version of this claim is wrong.** PrimeKG
*can* establish a weaker direct fact: that Haloperidol and CYP2D6 stand in an `enzyme`
relationship, or that a drug pair has *some* documented interaction. That is real evidence about
entity-level reality and it is exactly what `GRAPH_CONSISTENT` reports.

What it cannot establish is the **action** (inhibits vs induces vs metabolised-by) or the
**effect direction** (increases vs decreases exposure) -- which is where essentially all of a
DDI explanation's mechanistic content lives. Measured: all **2,672,628** drug-drug edges carry a
single label (`synergistic interaction`), and the four drug-protein labels (`target`, `enzyme`,
`transporter`, `carrier`) are direction-agnostic. That is why 100% of 6,338 linkable claims
measured not-polarity-checkable, and why this module may never return anything stronger than
"the entities are connected, and the mechanism remains unverified".

**Why E3 is a DIRECT edge only.** A multi-hop path is a discovery cue, not evidence. This
project measured 90.2% of apparent multi-hop evidence as spurious, and 30/30 `no_connection`
control pairs "find" a connection at 3 hops. E4 (a shared neighbour) is therefore reported as a
retrieval hypothesis and is deliberately NOT scored -- it exists so a reader can see why a claim
was retrieved, never to support it.

**Built from the node/edge tables rather than the igraph pickle** because only membership is
needed here: no path search, no centrality, no PageRank. Loading a 249 MB graph object to answer
"is there an edge between these two ids" would cost far more than the question is worth.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

E3_DIRECT = "E3_graph_direct"
E4_SHARED = "E4_graph_shared"
NO_GRAPH_EVIDENCE = "none"

# The only drug-protein labels PrimeKG has. Listed so a reader can see immediately that none of
# them encodes direction -- the whole argument for the rebuild, in four words.
DRUG_PROTEIN_RELATIONS = ("target", "enzyme", "transporter", "carrier")


@dataclass(frozen=True)
class GraphEvidence:
    """`relation` is PrimeKG's own edge label, carried through verbatim so a report can say
    exactly what the graph does and does not assert."""

    tier: str
    relation: str | None
    shared_neighbours: tuple[str, ...] = ()
    note: str = ""

    @property
    def direct(self) -> bool:
        return self.tier == E3_DIRECT


class GraphEvidenceIndex:
    """Direct-edge lookup keyed on (id, type) PAIRS.

    The pair is the key, never the id alone: `primekg_id` is confirmed NOT unique across
    entity types -- 33.7% of gene/protein ids collide with ids of other types
    (`docs/PROBLEMS.md` Component 2 Problem 6). Keying on the bare id would silently merge
    unrelated entities and manufacture edges that do not exist."""

    def __init__(self, edges: dict[frozenset, str], neighbours: dict[tuple, set]):
        self._edges = edges
        self._neighbours = neighbours

    @classmethod
    def build(cls, kg_csv: str | Path, wanted: set[tuple[str, str]],
              chunksize: int = 1_000_000, collect_neighbours: bool = False) -> "GraphEvidenceIndex":
        """Index only the endpoints a run actually produced.

        Restricting to `wanted` is what makes this tractable: PrimeKG has 8.1M edges, but a
        30-document run touches a few hundred entities.

        **`collect_neighbours` is OFF by default, and that is a performance fix with a
        principled justification, not a shortcut.** E4 (shared-neighbour) evidence is never
        scored -- this project measured 90.2% of apparent multi-hop evidence as spurious, and
        30/30 `no_connection` control pairs "find" a connection at 3 hops -- so building it costs
        real time for something that can only ever be reported, never counted. And the cost is
        not small: a single hub protein in `anatomy_protein_present` (3,036,406 edges on its own)
        can pull in thousands of neighbours, once per wanted endpoint. Measured: leaving this on
        made a 30-document run take >20 minutes, dominated entirely by set insertions for
        evidence that cannot affect a single score. Turn it on only for a diagnostic that
        actually reads E4.

        Vectorised with pandas masks rather than a Python row loop: 8.1M iterations of
        tuple-building in the interpreter was the other half of the same problem."""
        edges: dict[frozenset, str] = {}
        neighbours: dict[tuple, set] = {k: set() for k in wanted} if collect_neighbours else {}
        want_ids = {i for i, _ in wanted}  # cheap pre-filter before building any tuple
        cols = ["x_id", "x_type", "y_id", "y_type", "display_relation"]

        for chunk in pd.read_csv(kg_csv, usecols=cols, chunksize=chunksize, dtype=str):
            # Narrow to rows touching a wanted ID before doing anything per-row. This drops
            # ~8.1M rows to a few thousand in one vectorised pass.
            hit = chunk.x_id.isin(want_ids) | chunk.y_id.isin(want_ids)
            sub = chunk[hit]
            if sub.empty:
                continue
            for xi, xt, yi, yt, rel in zip(sub.x_id, sub.x_type, sub.y_id, sub.y_type,
                                           sub.display_relation):
                a, b = (xi, xt), (yi, yt)
                a_w, b_w = a in wanted, b in wanted
                if a_w and b_w:
                    edges.setdefault(frozenset((a, b)), rel)
                if collect_neighbours:
                    if a_w:
                        neighbours[a].add(b)
                    if b_w:
                        neighbours[b].add(a)
        return cls(edges, neighbours)

    def save(self, path: str | Path) -> None:
        """Persist so a re-run does not re-stream 8.1M edges. The index is a deterministic
        function of (kg.csv, wanted), so caching it is free of the reproducibility concerns
        that make the Component 3 link cache a committed artifact."""
        import pickle
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump({"edges": self._edges, "neighbours": self._neighbours}, f)

    @classmethod
    def load(cls, path: str | Path) -> "GraphEvidenceIndex":
        import pickle
        with Path(path).open("rb") as f:
            d = pickle.load(f)
        return cls(d["edges"], d["neighbours"])

    def lookup(self, subject_id: str | None, subject_type: str | None,
               object_id: str | None, object_type: str | None) -> GraphEvidence:
        """E3 if a direct typed edge exists, else E4 if the endpoints share a neighbour."""
        if not all((subject_id, subject_type, object_id, object_type)):
            return GraphEvidence(NO_GRAPH_EVIDENCE, None,
                                 note="an endpoint did not resolve, so the graph cannot be queried")
        a, b = (str(subject_id), str(subject_type)), (str(object_id), str(object_type))
        if a == b:
            return GraphEvidence(NO_GRAPH_EVIDENCE, None,
                                 note="both endpoints resolved to the same entity")

        rel = self._edges.get(frozenset((a, b)))
        if rel is not None:
            return GraphEvidence(
                E3_DIRECT, rel,
                note=(f"PrimeKG records a direct {rel!r} edge between these entities. This "
                      "establishes that the relationship EXISTS and of what type -- never its "
                      "action or direction, which the schema cannot encode."),
            )

        shared = self._neighbours.get(a, set()) & self._neighbours.get(b, set())
        if shared:
            return GraphEvidence(
                E4_SHARED, None, tuple(sorted(f"{i}:{t}" for i, t in shared))[:5],
                note=(f"endpoints share {len(shared)} neighbour(s) in PrimeKG. A retrieval "
                      "hypothesis ONLY -- 90.2% of apparent multi-hop evidence measured "
                      "spurious, so this is never scored."),
            )
        return GraphEvidence(NO_GRAPH_EVIDENCE, None,
                             note="PrimeKG records no direct edge and no shared neighbour")


def endpoints_from(frames) -> set[tuple[str, str]]:
    """Every (id, type) pair a set of frames refers to -- the `wanted` set for `build`."""
    out: set[tuple[str, str]] = set()
    for f in frames:
        if f.subject_id and f.subject_type:
            out.add((str(f.subject_id), str(f.subject_type)))
        if f.object_id and f.object_type:
            out.add((str(f.object_id), str(f.object_type)))
    return out
