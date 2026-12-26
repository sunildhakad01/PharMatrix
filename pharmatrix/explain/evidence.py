"""Graph evidence for a drug pair.

**This module does not explain the model.** It retrieves what the knowledge
graph records about two drugs: the entities both connect to, and by which
relations. That distinction is the whole design, and collapsing it is the
standard failure of "explainable AI" in this area.

A shared CYP3A4 target is a reason a *pharmacologist* might expect two drugs to
interact. It is not evidence that the model's score came from that gene. The
model is a relational network whose embeddings mix information from the whole
two-hop neighbourhood; nothing here recovers its internal reasoning, and
:mod:`experiments.explain_audit` measures how weakly this evidence actually
tracks the model's output.

So what is it for? A reader can check a retrieved path against the literature.
A prediction with a plausible mechanism is worth investigating before one
without. That is a genuine use, and it is smaller than "the model explains
itself".
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from pharmatrix.graph.hetero import INVERSE_SUFFIX, HeteroGraph

#: Relations that say nothing useful about a mechanism linking two drugs.
#: The interaction relation itself is excluded because a shared interaction
#: partner is the label, not evidence for it.
UNINFORMATIVE_RELATIONS: frozenset[str] = frozenset(
    {"Compound - interacts - Compound", "Compound - resembles - Compound"}
)


@dataclass(frozen=True)
class SharedNeighbour:
    """One entity that both drugs connect to."""

    kind: str
    identifier: str
    left_relation: str
    right_relation: str
    #: How many nodes of any kind this entity connects to overall. A hub shared
    #: by thousands of drugs carries little information about one pair.
    degree: int
    #: Adamic-Adar weight, 1 / log(degree): rare shared neighbours score high.
    weight: float

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "identifier": self.identifier,
            "left_relation": self.left_relation,
            "right_relation": self.right_relation,
            "degree": self.degree,
            "weight": self.weight,
        }


@dataclass(frozen=True)
class PairEvidence:
    """What the graph records about a pair, ranked by informativeness."""

    left: str
    right: str
    shared: tuple[SharedNeighbour, ...]
    #: Sum of weights: an aggregate of how much rare structure the pair shares.
    total_weight: float

    def by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for item in self.shared:
            counts[item.kind] += 1
        return dict(counts)

    def as_dict(self) -> dict[str, object]:
        return {
            "left": self.left,
            "right": self.right,
            "total_weight": self.total_weight,
            "counts_by_kind": self.by_kind(),
            "shared": [item.as_dict() for item in self.shared],
        }


def _compound_adjacency(
    graph: HeteroGraph, *, compound_kind: str = "Compound"
) -> dict[str, dict[tuple[str, int], str]]:
    """Map each drug to the neighbours it reaches, with the relation used.

    Returns drug identifier -> {(neighbour kind, slot) -> relation name}.

    The key carries the kind because node indices are per-kind: Gene slot 0 and
    Side Effect slot 0 are different entities that both index as 0. Keying on
    the slot alone silently merged them, so a drug's gene could be overwritten
    by its side effect and vanish from the evidence. A test caught it.

    Inverse relations are skipped: they carry the same edges as their forward
    counterpart and would double-count every path.
    """
    identifiers = graph.identifiers_by_kind.get(compound_kind, [])
    adjacency: dict[str, dict[tuple[str, int], str]] = {d: {} for d in identifiers}

    for name, relation in graph.relations.items():
        if relation.is_inverse or name.endswith(INVERSE_SUFFIX):
            continue
        if name in UNINFORMATIVE_RELATIONS:
            continue
        source_is_compound = relation.source_kind == compound_kind
        target_is_compound = relation.target_kind == compound_kind
        if not (source_is_compound or target_is_compound):
            continue
        # A compound-to-compound relation would make the "other end" a drug,
        # which is a different kind of evidence; those are excluded above.
        if source_is_compound and target_is_compound:
            continue

        if source_is_compound:
            drug_rows, other_rows = relation.edge_index[0], relation.edge_index[1]
            other_kind = relation.target_kind
        else:
            drug_rows, other_rows = relation.edge_index[1], relation.edge_index[0]
            other_kind = relation.source_kind

        for drug_slot, other_slot in zip(drug_rows, other_rows, strict=True):
            drug = identifiers[int(drug_slot)]
            adjacency[drug][other_kind, int(other_slot)] = name

    return adjacency


class EvidenceIndex:
    """Precomputed neighbourhoods, so a pair can be looked up cheaply."""

    def __init__(self, graph: HeteroGraph, *, compound_kind: str = "Compound") -> None:
        self.graph = graph
        self.compound_kind = compound_kind
        self._adjacency = _compound_adjacency(graph, compound_kind=compound_kind)
        # How many drugs each neighbour is attached to, used for the weight.
        counts: dict[tuple[str, int], int] = defaultdict(int)
        for neighbours in self._adjacency.values():
            for key in neighbours:
                counts[key] += 1
        self._degree = counts

    def drugs(self) -> list[str]:
        return sorted(self._adjacency)

    def evidence(self, left: str, right: str, *, limit: int = 20) -> PairEvidence:
        """Entities both drugs connect to, most informative first."""
        left_neighbours = self._adjacency.get(left, {})
        right_neighbours = self._adjacency.get(right, {})

        shared: list[SharedNeighbour] = []
        for key, left_relation in left_neighbours.items():
            right_relation = right_neighbours.get(key)
            if right_relation is None:
                continue
            kind, slot = key
            degree = self._degree.get(key, 1)
            # Adamic-Adar. A neighbour shared by two drugs is far more telling
            # than one shared by eight hundred, and degree is already measured
            # as the dominant shortcut on this data.
            weight = 1.0 / math.log(degree + 1.0) if degree > 1 else 1.0
            shared.append(
                SharedNeighbour(
                    kind=kind,
                    identifier=self.graph.identifiers_by_kind[kind][slot],
                    left_relation=left_relation,
                    right_relation=right_relation,
                    degree=degree,
                    weight=weight,
                )
            )

        shared.sort(key=lambda item: (-item.weight, item.kind, item.identifier))
        return PairEvidence(
            left=left,
            right=right,
            shared=tuple(shared[:limit]),
            total_weight=float(sum(item.weight for item in shared)),
        )

    def total_weights(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Aggregate evidence weight for many pairs, for correlation studies."""
        return np.array([self.evidence(a, b, limit=0).total_weight for a, b in pairs])
