"""Training loop for the R-GCN, sized for a free CPU runner.

Full-batch relational message passing over all 1,189,232 edges materialises a
message tensor of E x hidden_dim per layer, which is several hundred megabytes
before autograd keeps a copy for the backward pass. The lightweight profile
therefore trains on a compound-centric subgraph: the relations that plausibly
carry interaction signal, rather than every relation Hetionet has. Which
relations those are is an empirical question, and the ablation answers it instead
of assuming.

The training adjacency is whatever :func:`pharmatrix.graph.hetero.with_interaction_edges`
was given. This module never sees the full label set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor, nn

from pharmatrix.graph.hetero import HeteroGraph
from pharmatrix.models.gnn.rgcn import PharMatrixModel, RGCNConfig

Pair = tuple[str, str]

#: Relations kept by the lightweight profile. Chosen because each touches a
#: compound or links targets to one another, which is the path by which two drugs
#: could plausibly interact. The large Gene-to-ontology relations are excluded:
#: Gene-participates-Biological Process alone is 559,504 edges and connects drugs
#: only through very long paths.
COMPOUND_CENTRIC_RELATIONS: tuple[str, ...] = (
    "Compound - binds - Gene",
    "Compound - causes - Side Effect",
    "Compound - resembles - Compound",
    "Compound - treats - Disease",
    "Compound - palliates - Disease",
    "Compound - downregulates - Gene",
    "Compound - upregulates - Gene",
    "Pharmacologic Class - includes - Compound",
    "Gene - interacts - Gene",
    "Disease - associates - Gene",
    "Compound - interacts - Compound",
)


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    epochs: int = 100
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    patience: int = 15
    grad_clip: float = 1.0
    seed: int = 0
    relations: tuple[str, ...] | None = COMPOUND_CENTRIC_RELATIONS


@dataclass
class TrainingResult:
    """What a training run produced."""

    best_epoch: int
    best_validation_auroc: float
    epochs_run: int
    seconds: float
    num_parameters: int
    history: list[dict[str, float]] = field(default_factory=list)


@dataclass
class GraphTensors:
    """The encoder's inputs, as tensors."""

    node_features: Tensor
    feature_mask: Tensor
    edge_index: Tensor
    edge_type: Tensor
    relation_names: tuple[str, ...]
    compound_offset: int
    compound_index: dict[str, int]

    @property
    def num_nodes(self) -> int:
        return int(self.node_features.size(0))

    @property
    def num_relations(self) -> int:
        return len(self.relation_names)


def build_graph_tensors(
    graph: HeteroGraph,
    compound_features: np.ndarray,
    compound_mask: np.ndarray,
    *,
    relations: tuple[str, ...] | None = None,
    compound_kind: str = "Compound",
) -> GraphTensors:
    """Flatten a :class:`HeteroGraph` into the tensors the encoder consumes.

    Nodes of every kind share one index space here, because a single relational
    layer addresses them together. Only compounds carry molecular features; every
    other node gets zeros and a false mask, so the model can tell a gene's
    absent descriptor from a measured one.
    """
    flat = graph.global_index()
    kinds = graph.node_kinds()
    offsets: dict[str, int] = {}
    running = 0
    for kind in kinds:
        offsets[kind] = running
        running += graph.num_nodes(kind)
    total_nodes = running

    width = compound_features.shape[1] if compound_features.size else 0
    features = np.zeros((total_nodes, width), dtype=np.float32)
    mask = np.zeros(total_nodes, dtype=bool)
    compound_offset = offsets.get(compound_kind, 0)
    if width:
        span = graph.num_nodes(compound_kind)
        features[compound_offset : compound_offset + span] = compound_features
        mask[compound_offset : compound_offset + span] = compound_mask

    wanted = set(relations) if relations is not None else set(graph.relations)
    selected = tuple(sorted(name for name in graph.relations if name in wanted))

    columns: list[np.ndarray] = []
    types: list[np.ndarray] = []
    for relation_id, name in enumerate(selected):
        relation = graph.relations[name]
        source_offset = offsets[relation.source_kind]
        target_offset = offsets[relation.target_kind]
        edges = relation.edge_index
        if edges.shape[1] == 0:
            continue
        shifted = np.vstack([edges[0] + source_offset, edges[1] + target_offset])
        columns.append(shifted)
        types.append(np.full(edges.shape[1], relation_id, dtype=np.int64))

    edge_index = np.hstack(columns) if columns else np.zeros((2, 0), dtype=np.int64)
    edge_type = np.concatenate(types) if types else np.zeros(0, dtype=np.int64)

    compound_index = {
        identifier: flat[(compound_kind, identifier)]
        for identifier in graph.identifiers_by_kind.get(compound_kind, [])
    }

    return GraphTensors(
        node_features=torch.from_numpy(features),
        feature_mask=torch.from_numpy(mask),
        edge_index=torch.from_numpy(edge_index.astype(np.int64)),
        edge_type=torch.from_numpy(edge_type),
        relation_names=selected,
        compound_offset=compound_offset,
        compound_index=compound_index,
    )


def pairs_to_index(pairs: list[Pair], compound_index: dict[str, int]) -> Tensor:
    """Map drug-identifier pairs to the encoder's node indices."""
    usable = [
        (compound_index[a], compound_index[b])
        for a, b in pairs
        if a in compound_index and b in compound_index
    ]
    if not usable:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor(usable, dtype=torch.long).T


def train(
    model: PharMatrixModel,
    tensors: GraphTensors,
    train_pairs: Tensor,
    train_labels: Tensor,
    validation_pairs: Tensor,
    validation_labels: Tensor,
    config: TrainingConfig,
) -> TrainingResult:
    """Train with early stopping on validation AUROC.

    Selecting on AUROC rather than loss because the decision that matters is
    ranking: the interface shows a ranked list of candidates, and a model with
    better loss but worse ranking is worse for the task.
    """
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(config.seed)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()

    best_auroc = -1.0
    best_epoch = -1
    best_state: dict[str, Tensor] | None = None
    since_improvement = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(config.epochs):
        model.train()
        optimiser.zero_grad()
        logits = model(
            tensors.node_features,
            tensors.feature_mask,
            tensors.edge_index,
            tensors.edge_type,
            train_pairs,
        )
        loss = criterion(logits, train_labels)
        loss.backward()
        if config.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimiser.step()

        model.eval()
        with torch.no_grad():
            validation_logits = model(
                tensors.node_features,
                tensors.feature_mask,
                tensors.edge_index,
                tensors.edge_type,
                validation_pairs,
            )
            scores = torch.sigmoid(validation_logits).numpy()
        auroc = float(roc_auc_score(validation_labels.numpy(), scores))
        history.append(
            {"epoch": epoch, "train_loss": float(loss.item()), "validation_auroc": auroc}
        )

        if auroc > best_auroc:
            best_auroc = auroc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            since_improvement = 0
        else:
            since_improvement += 1
            if since_improvement >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return TrainingResult(
        best_epoch=best_epoch,
        best_validation_auroc=best_auroc,
        epochs_run=len(history),
        seconds=round(time.perf_counter() - started, 2),
        num_parameters=model.num_parameters(),
        history=history,
    )


@torch.no_grad()
def predict(model: PharMatrixModel, tensors: GraphTensors, pairs: Tensor) -> np.ndarray:
    """Score pairs with the trained model."""
    model.eval()
    logits = model(
        tensors.node_features,
        tensors.feature_mask,
        tensors.edge_index,
        tensors.edge_type,
        pairs,
    )
    return torch.sigmoid(logits).numpy()


def enable_determinism(threads: int = 1) -> None:
    """Make training reproducible run to run.

    Seeding alone is not enough. The encoder accumulates messages with
    ``index_add_``, whose summation order across threads is not fixed, so two
    runs with identical seeds drifted apart in the last few decimal places and
    produced exports differing at the fourth decimal of test AUROC.

    Single-threaded deterministic mode costs nothing measurable here: one
    relational layer's forward and backward pass takes 0.20s against 0.25s
    multi-threaded, because the work is a handful of large matmuls rather than
    many small ones. The shipped model is therefore exactly reproducible from
    its seed.
    """
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)


def make_model(
    tensors: GraphTensors,
    *,
    hidden_dim: int = 64,
    embedding_dim: int = 32,
    seed: int | None = None,
) -> PharMatrixModel:
    """Build the model, seeding initialisation when asked.

    The seed belongs here and not only in :func:`train`. Weights are created at
    construction, so seeding inside the training loop comes too late: two runs
    with the same configured seed start from different initialisations and end
    at different test scores. That is how this acquired a seed, after an export
    reproduced at AUROC 0.9433 where the previous one read 0.9526.
    """
    if seed is not None:
        torch.manual_seed(seed)
    return PharMatrixModel(
        RGCNConfig(
            num_nodes=tensors.num_nodes,
            num_relations=tensors.num_relations,
            feature_dim=int(tensors.node_features.size(1)),
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            num_layers=2,
            num_bases=8,
            dropout=0.3,
            decoder_hidden_dim=hidden_dim,
        )
    )
