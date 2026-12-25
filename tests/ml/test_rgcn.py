"""R-GCN encoder and decoder tests.

The symmetry and leakage properties are asserted on the model itself, not only
on the data pipeline: a decoder that is symmetric by construction cannot drift
into order-dependence, and a test that says so protects the property through
future refactors.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from pharmatrix.models.gnn.rgcn import (
    PharMatrixModel,
    RelationalLayer,
    RGCNConfig,
    RGCNEncoder,
    SymmetricDecoder,
)


@pytest.fixture
def config() -> RGCNConfig:
    return RGCNConfig(
        num_nodes=20,
        num_relations=3,
        feature_dim=6,
        hidden_dim=16,
        embedding_dim=8,
        num_layers=2,
        num_bases=2,
        dropout=0.0,
        decoder_hidden_dim=16,
    )


@pytest.fixture
def graph() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(20, 6, generator=generator)
    mask = torch.ones(20, dtype=torch.bool)
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 3, 2, 5, 4, 7, 6]], dtype=torch.long
    )
    edge_type = torch.tensor([0, 0, 1, 1, 2, 2, 0, 0], dtype=torch.long)
    return features, mask, edge_index, edge_type


# --- decoder symmetry -------------------------------------------------------


def test_decoder_is_symmetric_by_construction() -> None:
    torch.manual_seed(0)
    decoder = SymmetricDecoder(embedding_dim=12, hidden_dim=16, dropout=0.0).eval()
    left = torch.randn(5, 12)
    right = torch.randn(5, 12)

    forward = decoder(left, right)
    backward = decoder(right, left)

    assert torch.allclose(forward, backward, atol=1e-6)


def test_decoder_symmetry_holds_after_a_gradient_step() -> None:
    """Symmetry must be structural, not a property training could erode."""
    torch.manual_seed(0)
    decoder = SymmetricDecoder(embedding_dim=12, hidden_dim=16, dropout=0.0)
    optimiser = torch.optim.Adam(decoder.parameters(), lr=0.1)
    left, right = torch.randn(8, 12), torch.randn(8, 12)
    target = torch.randint(0, 2, (8,)).float()

    for _ in range(3):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            decoder(left, right), target
        )
        loss.backward()  # type: ignore[no-untyped-call]
        optimiser.step()

    decoder.eval()
    assert torch.allclose(decoder(left, right), decoder(right, left), atol=1e-6)


def test_pair_representation_is_symmetric() -> None:
    decoder = SymmetricDecoder(embedding_dim=4, hidden_dim=8)
    left, right = torch.randn(3, 4), torch.randn(3, 4)

    assert torch.allclose(
        decoder.pair_representation(left, right),
        decoder.pair_representation(right, left),
    )


# --- encoder ----------------------------------------------------------------


def test_encoder_output_shape(config: RGCNConfig, graph: tuple[torch.Tensor, ...]) -> None:
    features, mask, edge_index, edge_type = graph
    encoder = RGCNEncoder(config).eval()

    out = encoder(features, mask, edge_index, edge_type)

    assert out.shape == (config.num_nodes, config.hidden_dim)
    assert torch.isfinite(out).all()


def test_isolated_node_still_gets_an_embedding(
    config: RGCNConfig, graph: tuple[torch.Tensor, ...]
) -> None:
    """Nodes 8..19 have no edges; the self-loop must still produce a value."""
    features, mask, edge_index, edge_type = graph
    encoder = RGCNEncoder(config).eval()

    out = encoder(features, mask, edge_index, edge_type)

    assert torch.isfinite(out[15]).all()
    assert out[15].abs().sum() > 0


def test_feature_mask_changes_the_representation(
    config: RGCNConfig, graph: tuple[torch.Tensor, ...]
) -> None:
    """A masked-absent feature must be distinguishable from a measured zero."""
    features, _, edge_index, edge_type = graph
    encoder = RGCNEncoder(config).eval()
    zeros = torch.zeros_like(features)

    present = encoder(zeros, torch.ones(20, dtype=torch.bool), edge_index, edge_type)
    absent = encoder(zeros, torch.zeros(20, dtype=torch.bool), edge_index, edge_type)

    assert not torch.allclose(present, absent)


def test_relation_type_affects_message_passing() -> None:
    """Relabelling relations must change the output, or relations are ignored."""
    torch.manual_seed(0)
    layer = RelationalLayer(in_dim=5, out_dim=5, num_relations=3, num_bases=3).eval()
    x = torch.randn(6, 5)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)

    first = layer(x, edge_index, torch.tensor([0, 0, 0]))
    second = layer(x, edge_index, torch.tensor([1, 2, 1]))

    assert not torch.allclose(first, second)


def test_basis_count_is_capped_at_relation_count() -> None:
    layer = RelationalLayer(in_dim=4, out_dim=4, num_relations=2, num_bases=16)

    assert layer.num_bases == 2
    assert layer.bases.shape[0] == 2


def test_mean_aggregation_does_not_scale_with_degree() -> None:
    """Sum aggregation would let a hub dominate on degree alone."""
    torch.manual_seed(0)
    layer = RelationalLayer(in_dim=3, out_dim=3, num_relations=1, num_bases=1).eval()
    x = torch.ones(5, 3)

    # Node 0 receives one identical message; node 1 receives three.
    one = layer(x, torch.tensor([[2], [0]]), torch.tensor([0]))
    three = layer(x, torch.tensor([[2, 3, 4], [1, 1, 1]]), torch.tensor([0, 0, 0]))

    assert torch.allclose(one[0], three[1], atol=1e-6)


# --- the whole model --------------------------------------------------------


def test_model_scores_pairs_and_is_order_invariant(
    config: RGCNConfig, graph: tuple[torch.Tensor, ...]
) -> None:
    features, mask, edge_index, edge_type = graph
    model = PharMatrixModel(config).eval()
    pairs = torch.tensor([[0, 2, 4], [1, 3, 5]], dtype=torch.long)
    flipped = torch.tensor([[1, 3, 5], [0, 2, 4]], dtype=torch.long)

    forward = model(features, mask, edge_index, edge_type, pairs)
    backward = model(features, mask, edge_index, edge_type, flipped)

    assert forward.shape == (3,)
    assert torch.allclose(forward, backward, atol=1e-6)


def test_model_trains_and_reduces_loss(
    config: RGCNConfig, graph: tuple[torch.Tensor, ...]
) -> None:
    torch.manual_seed(0)
    features, mask, edge_index, edge_type = graph
    model = PharMatrixModel(config)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    pairs = torch.tensor([[0, 2, 4, 6, 8, 10], [1, 3, 5, 7, 9, 11]], dtype=torch.long)
    target = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    losses = []
    for _ in range(25):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(features, mask, edge_index, edge_type, pairs), target
        )
        loss.backward()  # type: ignore[no-untyped-call]
        optimiser.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_encoder_only_sees_the_edges_it_is_given(
    config: RGCNConfig, graph: tuple[torch.Tensor, ...]
) -> None:
    """Removing an edge must change the embeddings of the nodes it joined."""
    features, mask, edge_index, edge_type = graph
    model = PharMatrixModel(config).eval()

    full = model.encode(features, mask, edge_index, edge_type)
    without = model.encode(features, mask, edge_index[:, 2:], edge_type[2:])

    assert not torch.allclose(full[0], without[0], atol=1e-6)


def test_parameter_count_is_bounded_for_a_runner(config: RGCNConfig) -> None:
    model = PharMatrixModel(config)

    assert model.num_parameters() > 0
    # Sanity bound: basis decomposition must keep this far from per-relation
    # dense weights, so CPU training stays feasible.
    assert model.num_parameters() < 1_000_000
