"""Train a model and export it for browser inference.

Exports the embedding-free variant: 55,105 parameters against 1,578,529, for
0.012 AUROC in the transductive setting (see docs/rgcn_findings.md). A 28x
smaller model matters when the artefacts ship over GitHub Pages.

Negatives are degree-aware, because uniform sampling leaves a popularity
shortcut that the baselines measured at 0.9229 AUROC on its own.

Usage::

    python -m experiments.export_model --data-root <dir> --output frontend/public/model
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import torch

from pharmatrix.data.drugcentral import load_interaction_labels
from pharmatrix.data.hetionet import iter_compound_inchi, load_hetnet
from pharmatrix.evaluation.calibration import calibration_report, fit_temperature
from pharmatrix.evaluation.metrics import binary_metrics
from pharmatrix.export.onnx import export_for_browser
from pharmatrix.graph.hetero import build_graph, compound_feature_matrix, with_interaction_edges
from pharmatrix.molecular.features import featurize
from pharmatrix.sampling.splits import random_pair_split, sample_negatives_degree_aware
from pharmatrix.training.trainer import (
    TrainingConfig,
    build_graph_tensors,
    enable_determinism,
    make_model,
    pairs_to_index,
    predict,
    train,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("frontend/public/model"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # The artefact that ships must be reproducible from its seed alone.
    enable_determinism()

    hetnet = load_hetnet(next(args.data_root.glob("**/hetionet-v1.0.json.bz2")))
    compounds = {node.identifier for node in hetnet.compounds()}
    names = {node.identifier: node.name for node in hetnet.compounds()}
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

    features = featurize(dict(iter_compound_inchi(hetnet)))
    descriptors = features.descriptors
    centred = (descriptors - descriptors.mean(axis=0)) / (descriptors.std(axis=0) + 1e-9)
    by_drug = {drug: centred[i] for i, drug in enumerate(features.drug_ids)}

    split = random_pair_split(positives, seed=args.seed)
    observed = split.observed_pairs()
    train_negatives = sample_negatives_degree_aware(
        observed, drugs, len(split.train), seed=args.seed
    )
    validation_negatives = sample_negatives_degree_aware(
        observed, drugs, len(split.validation), seed=args.seed + 5_000
    )
    test_negatives = sample_negatives_degree_aware(
        observed, drugs, len(split.test), seed=args.seed + 10_000
    )

    graph = with_interaction_edges(build_graph(hetnet), split.message_passing)
    matrix, mask = compound_feature_matrix(graph, by_drug)
    tensors = build_graph_tensors(graph, matrix, mask, relations=TrainingConfig().relations)

    train_pairs = pairs_to_index(
        list(split.train) + list(train_negatives.pairs), tensors.compound_index
    )
    train_labels = torch.tensor([1.0] * len(split.train) + [0.0] * len(train_negatives.pairs))[
        : train_pairs.size(1)
    ]
    validation_pairs = pairs_to_index(
        list(split.validation) + list(validation_negatives.pairs), tensors.compound_index
    )
    validation_labels = torch.tensor(
        [1.0] * len(split.validation) + [0.0] * len(validation_negatives.pairs)
    )[: validation_pairs.size(1)]

    model = make_model(tensors, hidden_dim=64, embedding_dim=0, seed=args.seed)
    result = train(
        model,
        tensors,
        train_pairs,
        train_labels,
        validation_pairs,
        validation_labels,
        TrainingConfig(epochs=args.epochs, seed=args.seed),
    )
    print(
        f"trained: best epoch {result.best_epoch}, "
        f"validation AUROC {result.best_validation_auroc:.4f}"
    )

    test_pairs = pairs_to_index(
        list(split.test) + list(test_negatives.pairs), tensors.compound_index
    )
    test_truth = np.concatenate(
        [np.ones(len(split.test), dtype=int), np.zeros(len(test_negatives.pairs), dtype=int)]
    )[: test_pairs.size(1)]
    test_scores = predict(model, tensors, test_pairs)
    test_metrics = binary_metrics(test_truth, test_scores)
    print(
        f"held-out test AUROC {test_metrics.auroc:.4f}, AP {test_metrics.average_precision:.4f}"
    )

    # Calibration travels with the model so the interface can state what a score
    # means. The evaluation folds are 1:1 by construction; real pairs are not.
    validation_truth = np.concatenate(
        [
            np.ones(len(split.validation), dtype=int),
            np.zeros(len(validation_negatives.pairs), dtype=int),
        ]
    )[: validation_pairs.size(1)]
    scaler = fit_temperature(validation_truth, predict(model, tensors, validation_pairs))
    test_calibration = calibration_report(test_truth, test_scores)
    observed_rate = len(positives) / comb(len(drugs), 2)
    print(
        f"temperature {scaler.temperature:.3f}, test ECE "
        f"{test_calibration.expected_calibration_error:.4f}, observed base rate "
        f"{observed_rate:.4%} against 50% in evaluation"
    )

    # Embeddings for every compound in the graph, not only the labelled ones.
    # Drugs outside the training set still receive a representation, but the
    # inductive evaluation shows the model does not generalise to them, so they
    # are flagged and the interface must say so.
    with torch.no_grad():
        model.eval()
        all_embeddings = model.encode(
            tensors.node_features, tensors.feature_mask, tensors.edge_index, tensors.edge_type
        ).numpy()

    identifiers = sorted(tensors.compound_index)
    rows = np.stack([all_embeddings[tensors.compound_index[d]] for d in identifiers])
    trained_on = set(drugs)

    manifest = export_for_browser(
        model,
        rows,
        identifiers,
        args.output,
        drug_names={d: names[d] for d in identifiers if d in names},
    )
    print(f"exported {manifest.num_drugs} drugs, parity {manifest.max_absolute_difference:.2e}")

    # Evaluation provenance travels with the model, so the interface can never
    # show a metric that is not the one this export was measured at.
    (args.output / "evaluation.json").write_text(
        json.dumps(
            {
                "protocol": split.protocol,
                "negative_sampling": "degree_aware",
                "seed": args.seed,
                "test_auroc": test_metrics.auroc,
                "test_average_precision": test_metrics.average_precision,
                "validation_auroc": result.best_validation_auroc,
                "best_epoch": result.best_epoch,
                "num_parameters": result.num_parameters,
                "num_training_positives": len(split.train),
                "label_source": "DrugCentral class-level rules",
                "label_agreement_with_drugbank": 0.405,
                "test_ece": test_calibration.expected_calibration_error,
                "fitted_temperature": scaler.temperature,
                "evaluation_base_rate": 0.5,
                "observed_base_rate": observed_rate,
                "num_possible_pairs": comb(len(drugs), 2),
                "drugs_in_training_set": sorted(trained_on),
                "inductive_warning": (
                    "Drugs outside the training set receive embeddings but the drug-disjoint "
                    "evaluation shows no reliable generalisation to them."
                ),
            },
            indent=2,
        )
    )
    print(f"wrote {args.output / 'evaluation.json'}")


if __name__ == "__main__":
    main()
