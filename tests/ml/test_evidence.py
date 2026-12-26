"""Evidence retrieval, including what it must refuse to claim."""

from __future__ import annotations

import numpy as np
import pytest

from pharmatrix.explain.evidence import UNINFORMATIVE_RELATIONS, EvidenceIndex
from pharmatrix.graph.hetero import HeteroGraph, Relation


def _graph() -> HeteroGraph:
    """Five drugs, three genes, one side effect.

    A and B share gene G0 (rare, degree 2). A and C share gene G2, which every
    drug binds, so it is a hub and must rank below G0.
    """
    graph = HeteroGraph()
    graph.identifiers_by_kind["Compound"] = ["A", "B", "C", "D", "E"]
    graph.identifiers_by_kind["Gene"] = ["G0", "G1", "G2"]
    graph.identifiers_by_kind["Side Effect"] = ["S0"]
    for kind, names in graph.identifiers_by_kind.items():
        graph.index_by_kind[kind] = {n: i for i, n in enumerate(names)}

    binds = np.array(
        [
            [0, 1, 0, 2, 0, 1, 2, 3],  # compounds
            [0, 0, 2, 2, 1, 1, 1, 1],  # genes
        ]
    )
    graph.relations["Compound - binds - Gene"] = Relation(
        name="Compound - binds - Gene",
        source_kind="Compound",
        target_kind="Gene",
        edge_index=binds,
        directed=True,
    )
    graph.relations["Compound - causes - Side Effect"] = Relation(
        name="Compound - causes - Side Effect",
        source_kind="Compound",
        target_kind="Side Effect",
        edge_index=np.array([[0, 1], [0, 0]]),
        directed=True,
    )
    return graph


def test_shared_neighbours_are_found() -> None:
    index = EvidenceIndex(_graph())
    evidence = index.evidence("A", "B")
    found = {(item.kind, item.identifier) for item in evidence.shared}
    assert ("Gene", "G0") in found
    assert ("Side Effect", "S0") in found


def test_a_neighbour_only_one_drug_has_is_not_evidence() -> None:
    index = EvidenceIndex(_graph())
    evidence = index.evidence("A", "B")
    # G2 belongs to A and C, not B.
    assert ("Gene", "G2") not in {(i.kind, i.identifier) for i in evidence.shared}


def test_rare_shared_neighbours_outrank_hubs() -> None:
    """The whole point of the weighting, given degree dominates this data."""
    index = EvidenceIndex(_graph())
    evidence = index.evidence("A", "C")
    genes = [i for i in evidence.shared if i.kind == "Gene"]
    by_name = {i.identifier: i for i in genes}
    # G1 is bound by all four drugs; G2 by two. The rarer must weigh more.
    assert by_name["G2"].weight > by_name["G1"].weight
    assert evidence.shared[0].identifier == "G2"


def test_the_interaction_relation_is_never_used_as_evidence() -> None:
    """A shared interaction partner is the label leaking back as explanation."""
    assert "Compound - interacts - Compound" in UNINFORMATIVE_RELATIONS
    graph = _graph()
    graph.relations["Compound - interacts - Compound"] = Relation(
        name="Compound - interacts - Compound",
        source_kind="Compound",
        target_kind="Compound",
        edge_index=np.array([[0, 1], [2, 2]]),
        directed=False,
    )
    index = EvidenceIndex(graph)
    evidence = index.evidence("A", "B")
    assert all(i.kind != "Compound" for i in evidence.shared)


def test_inverse_relations_do_not_double_count() -> None:
    graph = _graph()
    forward = graph.relations["Compound - binds - Gene"]
    graph.relations["Gene - binds - Compound [inverse]"] = Relation(
        name="Gene - binds - Compound [inverse]",
        source_kind="Gene",
        target_kind="Compound",
        edge_index=forward.edge_index[::-1].copy(),
        directed=True,
        is_inverse=True,
    )
    index = EvidenceIndex(graph)
    evidence = index.evidence("A", "B")
    identities = [(i.kind, i.identifier) for i in evidence.shared]
    assert len(identities) == len(set(identities))


def test_a_pair_with_nothing_in_common_yields_no_evidence() -> None:
    # E has no edges at all. C and D would not do: both bind G1.
    index = EvidenceIndex(_graph())
    evidence = index.evidence("C", "E")
    assert evidence.shared == ()
    assert evidence.total_weight == 0.0


def test_an_unknown_drug_is_empty_rather_than_an_error() -> None:
    index = EvidenceIndex(_graph())
    assert index.evidence("A", "NOT_A_DRUG").shared == ()


def test_evidence_is_symmetric_in_its_pair() -> None:
    index = EvidenceIndex(_graph())
    left = index.evidence("A", "B")
    right = index.evidence("B", "A")
    assert {i.identifier for i in left.shared} == {i.identifier for i in right.shared}
    assert left.total_weight == pytest.approx(right.total_weight)


def test_total_weights_matches_per_pair_evidence() -> None:
    index = EvidenceIndex(_graph())
    pairs = [("A", "B"), ("C", "E")]
    bulk = index.total_weights(pairs)
    assert bulk[0] == pytest.approx(index.evidence("A", "B").total_weight)
    assert bulk[1] == 0.0
