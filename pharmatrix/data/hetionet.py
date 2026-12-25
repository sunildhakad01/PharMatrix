"""Loading Hetionet v1.0 with its per-element licence metadata intact.

Hetionet is distributed as a single bzip2-compressed JSON document. Every node
and edge carries a ``license`` and ``source`` attribute, because the hetnet
integrates resources whose terms differ. Those attributes decide what PharMatrix
may redistribute in a public GitHub Pages bundle, so they are first-class here
and are never dropped during loading.

Reference: Himmelstein et al., *Systematic integration of biomedical knowledge
prioritizes drugs for repurposing*, eLife 2017, doi:10.7554/eLife.26726.
Archive: doi:10.5281/zenodo.268568.
"""

from __future__ import annotations

import bz2
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Licences under which a resource may be redistributed inside a public,
# non-commercial research bundle. Hetionet writes these strings verbatim.
#
# Hetionet's Compound nodes are "CC BY-NC 4.0" (source: DrugBank) and its Side
# Effect nodes are "CC BY-NC-SA 4.0" (source: UMLS via SIDER 4.1). Both permit
# redistribution with attribution for non-commercial use, so PharMatrix's data
# bundle as a whole is non-commercial, and share-alike once side effects are
# included. This is a licence fact, not a legal opinion.
REDISTRIBUTABLE_LICENCES: frozenset[str] = frozenset(
    {
        "CC0 1.0",
        "CC BY 3.0",
        "CC BY 4.0",
        "CC BY-NC 4.0",
        "CC BY-NC-SA 4.0",
        "ODbL 1.0",
    }
)

# A missing ``license`` attribute means Hetionet found no licence for the
# source, not that the element is unlicensed-and-free. Those elements are
# excluded from anything PharMatrix republishes.
UNLICENSED = "__unlicensed__"


@dataclass(frozen=True)
class Node:
    """One Hetionet node, with provenance."""

    kind: str
    identifier: str
    name: str
    licence: str
    source: str
    inchi: str | None = None
    inchikey: str | None = None
    url: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.kind, self.identifier)

    @property
    def redistributable(self) -> bool:
        return self.licence in REDISTRIBUTABLE_LICENCES


@dataclass(frozen=True)
class Edge:
    """One Hetionet edge, with provenance.

    ``source_key`` and ``target_key`` are ``(kind, identifier)`` pairs, matching
    :attr:`Node.key`. ``direction`` preserves whether the metaedge is directed;
    Hetionet writes directed metaedges with ``>`` in the abbreviation.
    """

    source_key: tuple[str, str]
    target_key: tuple[str, str]
    kind: str
    directed: bool
    licence: str
    source: str
    metaedge: str

    @property
    def redistributable(self) -> bool:
        return self.licence in REDISTRIBUTABLE_LICENCES


@dataclass
class Hetnet:
    """An in-memory Hetionet graph."""

    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    def nodes_of_kind(self, kind: str) -> list[Node]:
        return [n for n in self.nodes if n.kind == kind]

    def compounds(self) -> list[Node]:
        return self.nodes_of_kind("Compound")

    def node_kind_counts(self) -> Counter[str]:
        return Counter(n.kind for n in self.nodes)

    def metaedge_counts(self) -> Counter[str]:
        return Counter(e.metaedge for e in self.edges)

    def licence_counts(self) -> dict[str, Counter[str]]:
        return {
            "nodes": Counter(n.licence for n in self.nodes),
            "edges": Counter(e.licence for e in self.edges),
        }

    def redistributable_subset(self) -> Hetnet:
        """The subgraph whose nodes and edges may all be republished.

        An edge is kept only when the edge itself and *both* endpoints are
        redistributable, since republishing an edge discloses its endpoints.
        """
        keep = {n.key for n in self.nodes if n.redistributable}
        nodes = [n for n in self.nodes if n.key in keep]
        edges = [
            e
            for e in self.edges
            if e.redistributable and e.source_key in keep and e.target_key in keep
        ]
        return Hetnet(nodes=nodes, edges=edges)


def _metaedge_name(kind: str, source_kind: str, target_kind: str, directed: bool) -> str:
    arrow = ">" if directed else "-"
    return f"{source_kind} {arrow} {kind} {arrow} {target_kind}"


def load_hetnet(path: str | Path) -> Hetnet:
    """Read ``hetionet-v1.0.json.bz2`` into a :class:`Hetnet`.

    The whole document is parsed into memory; Hetionet v1.0 is 47,031 nodes and
    2,250,197 edges, which fits comfortably, and streaming would complicate the
    licence bookkeeping for no real gain.
    """
    path = Path(path)
    if path.suffix == ".bz2":
        with bz2.open(path, "rt", encoding="utf-8") as handle:
            document: dict[str, Any] = json.load(handle)
    else:
        with path.open(encoding="utf-8") as handle:
            document = json.load(handle)

    nodes = [_parse_node(raw) for raw in document["nodes"]]
    edges = [_parse_edge(raw) for raw in document["edges"]]
    return Hetnet(nodes=nodes, edges=edges)


def _parse_node(raw: dict[str, Any]) -> Node:
    data = raw.get("data") or {}
    inchikey = data.get("inchikey")
    if isinstance(inchikey, str) and inchikey.startswith("InChIKey="):
        inchikey = inchikey[len("InChIKey=") :]
    return Node(
        kind=raw["kind"],
        identifier=str(raw["identifier"]),
        name=raw.get("name", ""),
        licence=data.get("license") or UNLICENSED,
        source=data.get("source") or "",
        inchi=data.get("inchi"),
        inchikey=inchikey,
        url=data.get("url"),
    )


def _edge_provenance(data: dict[str, Any]) -> str:
    """Hetionet writes a single ``source`` or a list under ``sources``."""
    if data.get("source"):
        return str(data["source"])
    sources = data.get("sources") or []
    return "|".join(str(s) for s in sources)


def _parse_edge(raw: dict[str, Any]) -> Edge:
    data = raw.get("data") or {}
    source_kind, source_id = raw["source_id"]
    target_kind, target_id = raw["target_id"]
    # Hetionet uses "both" for undirected metaedges and "forward" for the one
    # directed metaedge (Gene > regulates > Gene).
    directed = raw.get("direction", "both") != "both"
    return Edge(
        # Identifiers are mixed-type in the source document: Gene is an int,
        # Anatomy is a UBERON CURIE. Normalise to str so keys are hashable and
        # comparable across node and edge tables.
        source_key=(source_kind, str(source_id)),
        target_key=(target_kind, str(target_id)),
        kind=raw["kind"],
        directed=directed,
        licence=data.get("license") or UNLICENSED,
        source=_edge_provenance(data),
        metaedge=_metaedge_name(raw["kind"], source_kind, target_kind, directed),
    )


def iter_compound_inchi(hetnet: Hetnet) -> Iterator[tuple[str, str]]:
    """Yield ``(drugbank_id, inchi)`` for every compound that carries an InChI."""
    for node in hetnet.compounds():
        if node.inchi:
            yield node.identifier, node.inchi
