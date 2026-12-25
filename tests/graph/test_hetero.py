"""Graph indexing tests, on a small hand-built hetnet."""

from __future__ import annotations

import numpy as np
import pytest

from pharmatrix.data.hetionet import Edge, Hetnet, Node
from pharmatrix.graph.hetero import (
    INTERACTION_RELATION,
    INVERSE_SUFFIX,
    add_inverse_relations,
    build_graph,
    compound_feature_matrix,
    with_interaction_edges,
)


def _node(kind: str, identifier: str, licence: str = "CC0 1.0") -> Node:
    return Node(
        kind=kind, identifier=identifier, name=identifier, licence=licence, source="test"
    )


def _edge(
    source: tuple[str, str],
    target: tuple[str, str],
    kind: str,
    *,
    directed: bool = False,
    licence: str = "CC0 1.0",
) -> Edge:
    arrow = ">" if directed else "-"
    return Edge(
        source_key=source,
        target_key=target,
        kind=kind,
        directed=directed,
        licence=licence,
        source="test",
        metaedge=f"{source[0]} {arrow} {kind} {arrow} {target[0]}",
    )


@pytest.fixture
def hetnet() -> Hetnet:
    nodes = [
        _node("Compound", "DB1"),
        _node("Compound", "DB2"),
        _node("Compound", "DB3"),
        _node("Gene", "100"),
        _node("Gene", "200"),
    ]
    edges = [
        _edge(("Compound", "DB1"), ("Gene", "100"), "binds"),
        _edge(("Compound", "DB2"), ("Gene", "100"), "binds"),
        _edge(("Gene", "100"), ("Gene", "200"), "regulates", directed=True),
    ]
    return Hetnet(nodes=nodes, edges=edges)


def test_nodes_are_indexed_contiguously_per_kind(hetnet: Hetnet) -> None:
    graph = build_graph(hetnet)

    assert graph.num_nodes("Compound") == 3
    assert graph.num_nodes("Gene") == 2
    assert sorted(graph.index_by_kind["Compound"].values()) == [0, 1, 2]
    # Index order follows sorted identifiers, so it is stable across runs.
    assert graph.identifiers_by_kind["Compound"] == ["DB1", "DB2", "DB3"]


def test_edge_index_points_at_the_right_nodes(hetnet: Hetnet) -> None:
    graph = build_graph(hetnet)
    relation = graph.relations["Compound - binds - Gene"]

    assert relation.edge_index.shape == (2, 2)
    assert relation.edge_index.dtype == np.int64
    sources = {graph.identifiers_by_kind["Compound"][i] for i in relation.edge_index[0]}
    assert sources == {"DB1", "DB2"}
    assert set(relation.edge_index[1].tolist()) == {graph.index_of("Gene", "100")}


def test_isolated_node_keeps_an_index(hetnet: Hetnet) -> None:
    # DB3 has no edges; dropping it would shift every later index.
    graph = build_graph(hetnet)

    assert "DB3" in graph.index_by_kind["Compound"]
    assert graph.num_nodes("Compound") == 3


def test_unlicensed_elements_are_excluded_by_default() -> None:
    nodes = [_node("Compound", "DB1"), _node("Compound", "DB2")]
    edges = [_edge(("Compound", "DB1"), ("Compound", "DB2"), "resembles", licence="")]
    graph = build_graph(Hetnet(nodes=nodes, edges=edges))

    assert graph.total_edges() == 0
    assert (
        build_graph(Hetnet(nodes=nodes, edges=edges), redistributable_only=False).total_edges()
        == 1
    )


def test_global_index_is_unique_and_covers_every_node(hetnet: Hetnet) -> None:
    graph = build_graph(hetnet)
    flat = graph.global_index()

    assert len(flat) == graph.total_nodes() == 5
    assert sorted(flat.values()) == list(range(5))


# --- interaction edges ------------------------------------------------------


def test_interaction_edges_are_added_in_both_directions(hetnet: Hetnet) -> None:
    graph = with_interaction_edges(build_graph(hetnet), [("DB1", "DB2")])
    relation = graph.relations[INTERACTION_RELATION]

    # Symmetric relation: one pair becomes two directed entries.
    assert relation.num_edges == 2
    pairs = set(map(tuple, relation.edge_index.T.tolist()))
    left, right = graph.index_of("Compound", "DB1"), graph.index_of("Compound", "DB2")
    assert pairs == {(left, right), (right, left)}


def test_only_the_given_edges_reach_the_graph(hetnet: Hetnet) -> None:
    """The encoder sees the training edge set and nothing else."""
    graph = with_interaction_edges(build_graph(hetnet), [("DB1", "DB2")])
    relation = graph.relations[INTERACTION_RELATION]
    present = {
        tuple(
            sorted(
                (
                    graph.identifiers_by_kind["Compound"][a],
                    graph.identifiers_by_kind["Compound"][b],
                )
            )
        )
        for a, b in relation.edge_index.T.tolist()
    }

    assert present == {("DB1", "DB2")}
    assert ("DB1", "DB3") not in present


def test_unknown_drugs_are_skipped_not_indexed(hetnet: Hetnet) -> None:
    graph = with_interaction_edges(build_graph(hetnet), [("DB1", "DB_absent")])

    assert graph.relations[INTERACTION_RELATION].num_edges == 0


def test_adding_interactions_leaves_other_relations_untouched(hetnet: Hetnet) -> None:
    base = build_graph(hetnet)
    graph = with_interaction_edges(base, [("DB1", "DB2")])

    assert graph.relations["Compound - binds - Gene"].num_edges == 2
    assert base.relations.get(INTERACTION_RELATION) is None


# --- inverse relations ------------------------------------------------------


def test_inverse_is_added_for_directed_relations_only(hetnet: Hetnet) -> None:
    graph = add_inverse_relations(build_graph(hetnet))

    assert "Gene > regulates > Gene" + INVERSE_SUFFIX in graph.relations
    # Undirected relations are stored once; reversing would double their weight.
    assert "Compound - binds - Gene" + INVERSE_SUFFIX not in graph.relations


def test_inverse_relation_reverses_the_edge_index(hetnet: Hetnet) -> None:
    graph = add_inverse_relations(build_graph(hetnet))
    forward = graph.relations["Gene > regulates > Gene"]
    inverse = graph.relations["Gene > regulates > Gene" + INVERSE_SUFFIX]

    assert np.array_equal(inverse.edge_index[0], forward.edge_index[1])
    assert np.array_equal(inverse.edge_index[1], forward.edge_index[0])
    assert inverse.is_inverse


def test_adding_inverses_twice_is_idempotent(hetnet: Hetnet) -> None:
    once = add_inverse_relations(build_graph(hetnet))
    twice = add_inverse_relations(once)

    assert set(once.relations) == set(twice.relations)


# --- features ---------------------------------------------------------------


def test_feature_matrix_aligns_to_graph_index_order(hetnet: Hetnet) -> None:
    graph = build_graph(hetnet)
    features = {
        "DB1": np.array([1.0, 2.0], dtype=np.float32),
        "DB2": np.array([3.0, 4.0], dtype=np.float32),
        "DB3": np.array([5.0, 6.0], dtype=np.float32),
    }
    matrix, mask = compound_feature_matrix(graph, features)

    assert matrix.shape == (3, 2)
    assert mask.all()
    assert np.array_equal(matrix[graph.index_of("Compound", "DB2")], features["DB2"])


def test_missing_features_are_masked_not_silently_zero(hetnet: Hetnet) -> None:
    graph = build_graph(hetnet)
    features = {"DB1": np.array([1.0, 2.0], dtype=np.float32)}
    matrix, mask = compound_feature_matrix(graph, features)

    missing = graph.index_of("Compound", "DB3")
    assert not mask[missing]
    assert np.array_equal(matrix[missing], np.zeros(2, dtype=np.float32))
    # A zero row is a plausible real value, so the mask is the only signal.
    assert mask.sum() == 1


def test_degree_counts_both_endpoints(hetnet: Hetnet) -> None:
    graph = build_graph(hetnet)
    gene_degree = graph.degree("Gene")

    # Gene 100: bound by two compounds, plus one regulates edge.
    assert gene_degree[graph.index_of("Gene", "100")] == 3
    assert gene_degree[graph.index_of("Gene", "200")] == 1
