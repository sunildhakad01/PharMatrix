"""Indexing a heterogeneous biomedical graph into dense tensors.

This layer turns Hetionet's string-keyed nodes and edges into the contiguous
integer indices a graph neural network needs, while keeping two things true:

1. **No torch here.** Data preparation must run on a small runner, so this
   module depends on numpy alone. The PyTorch Geometric adapter lives beside the
   models and consumes what this produces.
2. **The adjacency is built from an explicit edge set.** Interaction edges enter
   the graph only through :func:`with_interaction_edges`, which takes the
   training edge set from a split. There is no path by which the full label set
   reaches the encoder, because the function that adds interactions never sees it.

Node indices are assigned per type, since relation-aware message passing
addresses nodes within a type. ``global_index`` is also provided for models that
want one flat node table.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from pharmatrix.data.hetionet import Hetnet, Node

#: The relation name used for drug-drug interaction edges added to the graph.
#: Hetionet has no such relation of its own, so it is namespaced to make clear
#: it comes from the label source and not from the hetnet.
INTERACTION_RELATION = "Compound - interacts - Compound"

#: Suffix marking a relation added so messages can flow against a directed edge.
INVERSE_SUFFIX = " [inverse]"

NodeKey = tuple[str, str]


@dataclass(frozen=True)
class Relation:
    """One typed edge set, as index arrays into the per-type node tables."""

    name: str
    source_kind: str
    target_kind: str
    #: Shape (2, num_edges): row 0 is source indices, row 1 target indices.
    edge_index: np.ndarray
    directed: bool
    is_inverse: bool = False

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


@dataclass
class HeteroGraph:
    """A heterogeneous graph with per-type node indices and typed relations."""

    #: node kind -> identifier -> index within that kind
    index_by_kind: dict[str, dict[str, int]] = field(default_factory=dict)
    #: node kind -> identifiers, positionally aligned with the indices above
    identifiers_by_kind: dict[str, list[str]] = field(default_factory=dict)
    relations: dict[str, Relation] = field(default_factory=dict)

    def num_nodes(self, kind: str) -> int:
        return len(self.identifiers_by_kind.get(kind, []))

    def node_kinds(self) -> list[str]:
        return sorted(self.identifiers_by_kind)

    def total_nodes(self) -> int:
        return sum(len(v) for v in self.identifiers_by_kind.values())

    def total_edges(self) -> int:
        return sum(r.num_edges for r in self.relations.values())

    def index_of(self, kind: str, identifier: str) -> int:
        return self.index_by_kind[kind][identifier]

    def global_index(self) -> dict[NodeKey, int]:
        """A single flat index over every node, ordered by kind then position."""
        flat: dict[NodeKey, int] = {}
        offset = 0
        for kind in self.node_kinds():
            for position, identifier in enumerate(self.identifiers_by_kind[kind]):
                flat[(kind, identifier)] = offset + position
            offset += len(self.identifiers_by_kind[kind])
        return flat

    def degree(self, kind: str) -> np.ndarray:
        """Total degree of each node of ``kind`` across every relation."""
        counts = np.zeros(self.num_nodes(kind), dtype=np.int64)
        for relation in self.relations.values():
            if relation.source_kind == kind:
                np.add.at(counts, relation.edge_index[0], 1)
            if relation.target_kind == kind:
                np.add.at(counts, relation.edge_index[1], 1)
        return counts

    def relation_summary(self) -> dict[str, int]:
        return {name: relation.num_edges for name, relation in sorted(self.relations.items())}


def build_graph(hetnet: Hetnet, *, redistributable_only: bool = True) -> HeteroGraph:
    """Index a hetnet into typed node tables and relations.

    With ``redistributable_only`` the graph is restricted to the subset whose
    licences permit republication. That is the default because the published
    artifact is the one that matters; pass ``False`` for a local-only experiment
    and say so in the experiment record.

    Nodes are indexed before edges are filtered, so an isolated node keeps its
    index rather than shifting every index after it.
    """
    source = hetnet.redistributable_subset() if redistributable_only else hetnet

    identifiers_by_kind: dict[str, list[str]] = defaultdict(list)
    index_by_kind: dict[str, dict[str, int]] = defaultdict(dict)
    for node in sorted(source.nodes, key=lambda n: (n.kind, n.identifier)):
        if node.identifier in index_by_kind[node.kind]:
            continue
        index_by_kind[node.kind][node.identifier] = len(identifiers_by_kind[node.kind])
        identifiers_by_kind[node.kind].append(node.identifier)

    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    metadata: dict[str, tuple[str, str, bool]] = {}
    for edge in source.edges:
        source_kind, source_id = edge.source_key
        target_kind, target_id = edge.target_key
        source_index = index_by_kind.get(source_kind, {}).get(source_id)
        target_index = index_by_kind.get(target_kind, {}).get(target_id)
        if source_index is None or target_index is None:
            continue
        grouped[edge.metaedge].append((source_index, target_index))
        metadata[edge.metaedge] = (source_kind, target_kind, edge.directed)

    relations: dict[str, Relation] = {}
    for name, pairs in grouped.items():
        source_kind, target_kind, directed = metadata[name]
        relations[name] = Relation(
            name=name,
            source_kind=source_kind,
            target_kind=target_kind,
            edge_index=_to_edge_index(pairs),
            directed=directed,
        )

    return HeteroGraph(
        index_by_kind=dict(index_by_kind),
        identifiers_by_kind=dict(identifiers_by_kind),
        relations=relations,
    )


def with_interaction_edges(
    graph: HeteroGraph,
    training_edges: tuple[tuple[str, str], ...] | list[tuple[str, str]],
    *,
    compound_kind: str = "Compound",
) -> HeteroGraph:
    """Return a copy of ``graph`` with training interaction edges added.

    ``training_edges`` must be a split's ``message_passing`` set and nothing
    wider. This function cannot check that for itself — a tuple of pairs carries
    no provenance — so the guarantee is enforced where the split is built and
    asserted by the leakage tests.

    Interaction is symmetric, so each pair is added in both directions: a graph
    encoder propagating over a single direction would make the representation
    depend on an arbitrary identifier ordering.
    """
    compounds = graph.index_by_kind.get(compound_kind, {})
    indexed: list[tuple[int, int]] = []
    skipped = 0
    for drug_a, drug_b in training_edges:
        left = compounds.get(drug_a)
        right = compounds.get(drug_b)
        if left is None or right is None:
            skipped += 1
            continue
        indexed.append((left, right))
        indexed.append((right, left))

    relations = dict(graph.relations)
    relations[INTERACTION_RELATION] = Relation(
        name=INTERACTION_RELATION,
        source_kind=compound_kind,
        target_kind=compound_kind,
        edge_index=_to_edge_index(indexed),
        directed=False,
    )
    return HeteroGraph(
        index_by_kind=graph.index_by_kind,
        identifiers_by_kind=graph.identifiers_by_kind,
        relations=relations,
    )


def add_inverse_relations(graph: HeteroGraph) -> HeteroGraph:
    """Add a reversed copy of every directed relation.

    Without an inverse, a node can only receive messages along the direction the
    source database happened to record, so a gene that is only ever a regulation
    target would learn nothing from its regulators. Undirected relations are
    skipped: Hetionet already stores them once and reversing them would double
    their weight relative to directed ones.
    """
    relations = dict(graph.relations)
    for name, relation in graph.relations.items():
        if not relation.directed or relation.is_inverse:
            continue
        inverse_name = name + INVERSE_SUFFIX
        if inverse_name in relations:
            continue
        relations[inverse_name] = Relation(
            name=inverse_name,
            source_kind=relation.target_kind,
            target_kind=relation.source_kind,
            edge_index=relation.edge_index[::-1].copy(),
            directed=True,
            is_inverse=True,
        )
    return HeteroGraph(
        index_by_kind=graph.index_by_kind,
        identifiers_by_kind=graph.identifiers_by_kind,
        relations=relations,
    )


def compound_feature_matrix(
    graph: HeteroGraph,
    features_by_drug: dict[str, np.ndarray],
    *,
    compound_kind: str = "Compound",
) -> tuple[np.ndarray, np.ndarray]:
    """Align per-drug feature vectors to the graph's compound index order.

    Returns the matrix and a boolean mask marking which rows had a real feature
    vector. Drugs without features get a zero row, and the mask is what tells a
    model that the row is absent rather than measured; models must consume the
    mask rather than inferring absence from zeros.
    """
    identifiers = graph.identifiers_by_kind.get(compound_kind, [])
    width = len(next(iter(features_by_drug.values()))) if features_by_drug else 0
    matrix = np.zeros((len(identifiers), width), dtype=np.float32)
    mask = np.zeros(len(identifiers), dtype=bool)
    for position, identifier in enumerate(identifiers):
        vector = features_by_drug.get(identifier)
        if vector is None:
            continue
        matrix[position] = vector
        mask[position] = True
    return matrix, mask


def _to_edge_index(pairs: list[tuple[int, int]]) -> np.ndarray:
    if not pairs:
        return np.zeros((2, 0), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64).T


def compound_nodes_by_identifier(hetnet: Hetnet) -> dict[str, Node]:
    return {node.identifier: node for node in hetnet.compounds()}
