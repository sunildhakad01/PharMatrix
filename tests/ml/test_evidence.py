"""Evidence retrieval, including what it must refuse to claim."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from pharmatrix.explain.evidence import UNINFORMATIVE_RELATIONS, EvidenceIndex
from pharmatrix.explain.export import export_evidence
from pharmatrix.graph.hetero import HeteroGraph, Relation


def _graph() -> HeteroGraph:
    """Five drugs, three genes, one side effect.

    A and B share gene G0 (rare, degree 2). A and C share gene G2, which every
    drug binds, so it is a hub and must rank below G0.
    """
    graph = HeteroGraph()
    graph.identifiers_by_kind["Compound"] = ["A", "B", "C", "D", "E"]
    # G3 belongs to D alone: no pair can share it, so the export must drop it.
    graph.identifiers_by_kind["Gene"] = ["G0", "G1", "G2", "G3"]
    graph.identifiers_by_kind["Side Effect"] = ["S0"]
    for kind, names in graph.identifiers_by_kind.items():
        graph.index_by_kind[kind] = {n: i for i, n in enumerate(names)}

    binds = np.array(
        [
            [0, 1, 0, 2, 0, 1, 2, 3, 3],  # compounds
            [0, 0, 2, 2, 1, 1, 1, 1, 3],  # genes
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


def test_exported_neighbour_ids_ascend_within_each_drug(tmp_path: Path) -> None:
    """The browser intersects two drugs with a two-pointer merge.

    That merge is only correct if each drug's neighbour ids ascend. The
    invariant lives in Python but is relied on in TypeScript, so it is pinned
    here rather than left to the export happening to sort.
    """
    index = EvidenceIndex(_graph())
    result = export_evidence(index, ["A", "B", "C", "D", "E"], tmp_path, min_shared=1)
    raw = result.blob.read_bytes()
    drugs = result.num_drugs
    offsets = np.frombuffer(raw, dtype="<u4", count=drugs + 1)
    neighbours = np.frombuffer(
        raw, dtype="<u4", count=result.num_entries, offset=(drugs + 1) * 4
    )
    for start, end in itertools.pairwise(offsets):
        slice_ = neighbours[int(start) : int(end)]
        assert list(slice_) == sorted(slice_)


def test_export_drops_neighbours_no_two_drugs_share(tmp_path: Path) -> None:
    """Lossless for pair queries, and it removes most of the real table."""
    index = EvidenceIndex(_graph())
    everything = export_evidence(
        index, ["A", "B", "C", "D", "E"], tmp_path / "all", min_shared=1
    )
    shared_only = export_evidence(index, ["A", "B", "C", "D", "E"], tmp_path / "pairs")
    assert shared_only.num_neighbours < everything.num_neighbours
    # S0 belongs to A and B, so it must survive the filter.
    header = json.loads(shared_only.header.read_text())
    assert any(n["name"] == "S0" for n in header["neighbours"])


def test_export_header_counts_match_the_blob(tmp_path: Path) -> None:
    index = EvidenceIndex(_graph())
    result = export_evidence(index, ["A", "B", "C", "D", "E"], tmp_path)
    header = json.loads(result.header.read_text())
    expected = (header["num_drugs"] + 1) * 4 + header["num_entries"] * 5
    assert result.blob_bytes == expected


def test_export_uses_readable_names_and_falls_back_to_identifiers(tmp_path: Path) -> None:
    """A reader must not be shown "C0017181" where "haemorrhage" is meant."""
    index = EvidenceIndex(_graph())
    result = export_evidence(
        index,
        ["A", "B", "C", "D", "E"],
        tmp_path,
        names={("Side Effect", "S0"): "Gastrointestinal haemorrhage"},
    )
    names = {n["name"] for n in json.loads(result.header.read_text())["neighbours"]}
    assert "Gastrointestinal haemorrhage" in names
    # G0 has no mapping, so its identifier survives rather than becoming blank.
    assert "G0" in names


def test_export_covers_every_drug_it_is_given(tmp_path: Path) -> None:
    """The browser indexes by position, so the table must span the full order.

    A table built over a shorter drug list still indexes cleanly and silently
    returns another drug's neighbours; that shipped once.
    """
    index = EvidenceIndex(_graph())
    order = ["A", "B", "C", "D", "E"]
    result = export_evidence(index, order, tmp_path)
    assert result.num_drugs == len(order)
    header = json.loads(result.header.read_text())
    assert header["num_drugs"] == len(order)
