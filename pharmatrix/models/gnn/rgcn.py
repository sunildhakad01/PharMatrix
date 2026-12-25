"""Relational graph convolution over the biomedical knowledge graph.

The encoder is an R-GCN: each biological relation gets its own transformation,
so "binds a gene" and "causes a side effect" are not averaged into one
undifferentiated neighbourhood. Basis decomposition keeps the parameter count
bounded, which matters because the graph has 17 licensed relations and doubling
them with inverses would otherwise multiply the weights.

Two design choices follow from the measured baselines rather than from taste:

- The decoder consumes a **symmetric** pair representation, so the score for
  (A,B) equals the score for (B,A) by construction rather than by training.
- A drug's input features are its molecular descriptors plus a learned
  embedding. The molecular part is what carries any signal to drugs the graph has
  not seen; the baselines showed that degree and neighbourhood features carry
  almost none (AUROC 0.5492 at best on the drug-disjoint split).

Everything here is CPU-first. Training must fit a free GitHub Actions runner.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class RGCNConfig:
    """Hyperparameters for the encoder and decoder."""

    num_nodes: int
    num_relations: int
    feature_dim: int
    hidden_dim: int = 128
    #: Width of the learned per-node embedding. Set to 0 to remove it, which
    #: forces the encoder to rely on molecular features and graph structure.
    #: A learned table cannot transfer to a drug held out of training: its row
    #: stays at initialisation, so the inductive setting needs this at 0.
    embedding_dim: int = 64
    num_layers: int = 2
    num_bases: int = 16
    dropout: float = 0.3
    decoder_hidden_dim: int = 128


class RelationalLayer(nn.Module):
    """One R-GCN layer with basis decomposition.

    Written directly rather than taken from a library so the message passing is
    inspectable: the whole point of this project is that the adjacency contains
    exactly the edges it should, and an opaque layer makes that harder to audit.

    Each relation r has weight ``W_r = sum_b a_{r,b} B_b`` over shared bases B,
    so parameters grow with the number of bases, not the number of relations.
    """

    def __init__(self, in_dim: int, out_dim: int, num_relations: int, num_bases: int) -> None:
        super().__init__()
        num_bases = min(num_bases, num_relations)
        self.num_relations = num_relations
        self.num_bases = num_bases
        self.bases = nn.Parameter(torch.empty(num_bases, in_dim, out_dim))
        self.coefficients = nn.Parameter(torch.empty(num_relations, num_bases))
        self.self_loop = nn.Linear(in_dim, out_dim)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.bases)
        nn.init.xavier_uniform_(self.coefficients)
        self.self_loop.reset_parameters()
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_type: Tensor) -> Tensor:
        """Propagate messages.

        ``edge_index`` is (2, E) with row 0 the source and row 1 the target;
        ``edge_type`` is (E,) giving each edge's relation.
        """
        # (num_relations, in_dim, out_dim)
        weights = torch.einsum("rb,bio->rio", self.coefficients, self.bases)

        source, target = edge_index[0], edge_index[1]
        out = torch.zeros(x.size(0), weights.size(2), dtype=x.dtype, device=x.device)

        # One dense matmul per relation. Gathering a weight matrix per edge
        # instead (weights[edge_type]) would materialise E x in_dim x out_dim
        # floats, which is about 4 GB for this graph's 350k edges and was enough
        # to have the kernel kill the first training run.
        for relation in range(self.num_relations):
            selected = (edge_type == relation).nonzero(as_tuple=True)[0]
            if selected.numel() == 0:
                continue
            messages = x[source[selected]] @ weights[relation]
            out.index_add_(0, target[selected], messages)

        # Mean aggregation. Sum would let a hub dominate purely by degree, and
        # degree is already shown to be a shortcut on this dataset.
        counts = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        counts.index_add_(0, target, torch.ones_like(target, dtype=x.dtype))
        out = out / counts.clamp(min=1).unsqueeze(1)

        aggregated: Tensor = out + self.self_loop(x) + self.bias
        return aggregated


class RGCNEncoder(nn.Module):
    """Stacked relational layers producing one embedding per node.

    Input is the concatenation of a learned per-node embedding and the node's
    molecular features. Nodes without molecular features receive zeros there and
    are flagged by ``feature_mask``; the mask is concatenated as a column so the
    model can tell an absent feature from a measured zero.
    """

    def __init__(self, config: RGCNConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = (
            nn.Embedding(config.num_nodes, config.embedding_dim)
            if config.embedding_dim > 0
            else None
        )
        # +1 for the feature-present mask column.
        in_dim = config.embedding_dim + config.feature_dim + 1

        dims = [in_dim] + [config.hidden_dim] * config.num_layers
        self.layers = nn.ModuleList(
            [
                RelationalLayer(dims[i], dims[i + 1], config.num_relations, config.num_bases)
                for i in range(config.num_layers)
            ]
        )
        self.dropout = nn.Dropout(config.dropout)
        if self.embedding is not None:
            nn.init.xavier_uniform_(self.embedding.weight)

    def forward(
        self,
        node_features: Tensor,
        feature_mask: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
    ) -> Tensor:
        blocks: list[Tensor] = []
        if self.embedding is not None:
            node_ids = torch.arange(node_features.size(0), device=node_features.device)
            blocks.append(self.embedding(node_ids))
        blocks.append(node_features)
        blocks.append(feature_mask.unsqueeze(1).to(node_features))
        x = torch.cat(blocks, dim=1)
        for position, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_type)
            if position < len(self.layers) - 1:
                x = self.dropout(torch.relu(x))
        return x


class SymmetricDecoder(nn.Module):
    """Score a drug pair from two node embeddings, symmetrically.

    The pair representation is built from the element-wise product and the
    absolute difference, both symmetric, so no training is needed to make the
    model order-invariant and no evaluation can be flattered by it.

    This module is what gets exported to ONNX for browser inference: the encoder
    stays offline and its embeddings are precomputed, which is why the decoder is
    deliberately small and free of graph operations.
    """

    def __init__(self, embedding_dim: int, hidden_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2 * embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def pair_representation(self, left: Tensor, right: Tensor) -> Tensor:
        representation: Tensor = torch.cat([left * right, (left - right).abs()], dim=1)
        return representation

    def forward(self, left: Tensor, right: Tensor) -> Tensor:
        """Return logits. Apply a sigmoid outside, or use BCEWithLogitsLoss."""
        logits: Tensor = self.network(self.pair_representation(left, right)).squeeze(-1)
        return logits


class PharMatrixModel(nn.Module):
    """The encoder and decoder as one trainable unit."""

    def __init__(self, config: RGCNConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = RGCNEncoder(config)
        self.decoder = SymmetricDecoder(
            embedding_dim=config.hidden_dim,
            hidden_dim=config.decoder_hidden_dim,
            dropout=config.dropout,
        )

    def encode(
        self,
        node_features: Tensor,
        feature_mask: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
    ) -> Tensor:
        embeddings: Tensor = self.encoder(node_features, feature_mask, edge_index, edge_type)
        return embeddings

    def forward(
        self,
        node_features: Tensor,
        feature_mask: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        pair_index: Tensor,
    ) -> Tensor:
        """Score pairs given as a (2, num_pairs) tensor of node indices."""
        embeddings = self.encode(node_features, feature_mask, edge_index, edge_type)
        logits: Tensor = self.decoder(embeddings[pair_index[0]], embeddings[pair_index[1]])
        return logits

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
