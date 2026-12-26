"""Train the R-GCN and compare it with the recorded baselines.

Usage::

    python -m experiments.train_rgcn --data-root <dir> --seeds 3

Writes ``reports/rgcn_results.json``. Evaluated under the same protocols,
samplers and seeds as ``experiments.baselines``, so the comparison is like for
like.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from pharmatrix.config import ExperimentConfig, config_from_mapping, load_config
from pharmatrix.data.drugcentral import load_interaction_labels
from pharmatrix.data.hetionet import iter_compound_inchi, load_hetnet
from pharmatrix.evaluation.metrics import binary_metrics
from pharmatrix.graph.hetero import build_graph, compound_feature_matrix, with_interaction_edges
from pharmatrix.molecular.features import featurize
from pharmatrix.sampling.splits import (
    Split,
    drug_disjoint_split,
    random_pair_split,
    sample_negatives,
    sample_negatives_degree_aware,
    training_drugs,
)
from pharmatrix.training.trainer import (
    TrainingConfig,
    build_graph_tensors,
    make_model,
    pairs_to_index,
    predict,
    train,
)

Pair = tuple[str, str]


def negatives_for(
    split: Split, drugs: list[str], strategy: str, seed: int
) -> tuple[list[Pair], list[Pair], list[Pair]]:
    """Negatives for each fold, population-matched to that fold's positives."""
    sampler = sample_negatives if strategy == "uniform" else sample_negatives_degree_aware
    observed = split.observed_pairs()
    seen = training_drugs(split)

    if split.protocol == "drug_disjoint":
        unseen_validation = {d for p in split.validation for d in p if d not in seen}
        unseen_test = {d for p in split.test for d in p if d not in seen}
        train_negatives = sampler(observed, sorted(seen), len(split.train), seed=seed)
        validation_negatives = sampler(
            observed,
            drugs,
            len(split.validation),
            seed=seed + 5_000,
            must_touch=unseen_validation,
        )
        test_negatives = sampler(
            observed, drugs, len(split.test), seed=seed + 10_000, must_touch=unseen_test
        )
    else:
        train_negatives = sampler(observed, drugs, len(split.train), seed=seed)
        validation_negatives = sampler(
            observed, drugs, len(split.validation), seed=seed + 5_000
        )
        test_negatives = sampler(observed, drugs, len(split.test), seed=seed + 10_000)

    return (
        list(train_negatives.pairs),
        list(validation_negatives.pairs),
        list(test_negatives.pairs),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        help="An experiment profile from configs/. Flags below override it.",
    )
    # These default to None so an explicitly passed flag can be told apart from
    # an absent one, and so override a profile. argparse defaults would not.
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument(
        "--embedding-dim",
        type=int,
        help="Width of the learned per-node embedding; 0 removes it.",
    )
    parser.add_argument("--protocols", nargs="+")
    parser.add_argument("--negative-sampling", nargs="+")
    parser.add_argument("--output", type=Path, default=Path("reports/rgcn_results.json"))
    args = parser.parse_args()

    profile = (
        load_config(args.config)
        if args.config
        else ExperimentConfig(name="default", seeds=1, epochs=120)
    )
    settings = config_from_mapping(
        {
            "name": profile.name,
            "seeds": args.seeds if args.seeds is not None else profile.seeds,
            "epochs": args.epochs if args.epochs is not None else profile.epochs,
            "hidden_dim": (
                args.hidden_dim if args.hidden_dim is not None else profile.hidden_dim
            ),
            "embedding_dim": (
                args.embedding_dim if args.embedding_dim is not None else profile.embedding_dim
            ),
            "protocols": args.protocols or list(profile.protocols),
            "negative_sampling": (args.negative_sampling or list(profile.negative_sampling)),
        },
        source="the command line",
    )
    print(f"profile {settings.name}: {settings}")

    hetnet_path = next(args.data_root.glob("**/hetionet-v1.0.json.bz2"))
    hetnet = load_hetnet(hetnet_path)
    compounds = {node.identifier for node in hetnet.compounds()}
    drugcentral = args.data_root / "drugcentral"
    labels = load_interaction_labels(
        drugcentral / "ddi.copy",
        drugcentral / "tbl_drug_class.copy",
        drugcentral / "tbl_struct2drgclass.copy",
        drugcentral / "tbl_identifier.copy",
        restrict_to=compounds,
    )
    positives = [label.pair for label in labels]
    drugs = sorted({drug for pair in positives for drug in pair})
    print(f"{len(positives):,} positives over {len(drugs)} drugs")

    features = featurize(dict(iter_compound_inchi(hetnet)))
    descriptors = features.descriptors
    centred = (descriptors - descriptors.mean(axis=0)) / (descriptors.std(axis=0) + 1e-9)
    by_drug = {drug: centred[i] for i, drug in enumerate(features.drug_ids)}

    base_graph = build_graph(hetnet)
    records: list[dict[str, object]] = []

    for seed in range(settings.seeds):
        candidates = (
            random_pair_split(positives, seed=seed),
            drug_disjoint_split(positives, seed=seed),
        )
        for split in (s for s in candidates if s.protocol in settings.protocols):
            for strategy in settings.negative_sampling:
                print(f"  seed {seed} | {split.protocol} | {strategy}")
                train_negatives, validation_negatives, test_negatives = negatives_for(
                    split, drugs, strategy, seed
                )

                # The encoder's adjacency is the training positives only.
                graph = with_interaction_edges(base_graph, split.message_passing)
                compound_matrix, compound_mask = compound_feature_matrix(graph, by_drug)
                tensors = build_graph_tensors(
                    graph,
                    compound_matrix,
                    compound_mask,
                    relations=TrainingConfig().relations,
                )

                train_pairs = pairs_to_index(
                    list(split.train) + train_negatives, tensors.compound_index
                )
                train_labels = torch.tensor(
                    [1.0] * len(split.train) + [0.0] * len(train_negatives)
                )[: train_pairs.size(1)]
                validation_pairs = pairs_to_index(
                    list(split.validation) + validation_negatives, tensors.compound_index
                )
                validation_labels = torch.tensor(
                    [1.0] * len(split.validation) + [0.0] * len(validation_negatives)
                )[: validation_pairs.size(1)]
                test_pairs = pairs_to_index(
                    list(split.test) + test_negatives, tensors.compound_index
                )
                test_labels = np.concatenate(
                    [
                        np.ones(len(split.test), dtype=int),
                        np.zeros(len(test_negatives), dtype=int),
                    ]
                )[: test_pairs.size(1)]

                model = make_model(
                    tensors,
                    hidden_dim=settings.hidden_dim,
                    embedding_dim=settings.embedding_dim,
                    seed=seed,
                )
                result = train(
                    model,
                    tensors,
                    train_pairs,
                    train_labels,
                    validation_pairs,
                    validation_labels,
                    TrainingConfig(epochs=settings.epochs, seed=seed),
                )
                scores = predict(model, tensors, test_pairs)
                metrics = binary_metrics(test_labels, scores)
                print(
                    f"    test AUROC {metrics.auroc:.4f} | AP {metrics.average_precision:.4f} "
                    f"| best epoch {result.best_epoch} | {result.seconds:.0f}s "
                    f"| {result.num_parameters:,} params"
                )
                records.append(
                    {
                        "model": "rgcn" if settings.embedding_dim else "rgcn_no_embedding",
                        "embedding_dim": settings.embedding_dim,
                        "protocol": split.protocol,
                        "negative_sampling": strategy,
                        "seed": seed,
                        "relations": list(tensors.relation_names),
                        "num_edges": int(tensors.edge_index.size(1)),
                        "training": asdict(result),
                        "metrics": metrics.as_dict(),
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": records}, indent=2))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
