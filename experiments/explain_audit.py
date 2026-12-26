"""Measure whether graph evidence tracks the model's output.

The claim under test is the one every "explainable AI for drug interactions"
paper makes implicitly: that shared mechanistic structure is why the model
scores a pair highly. If that holds, evidence weight and model score should
agree. If it does not, retrieved paths are a plausible story told next to a
prediction they do not account for — and saying so is the point of this script.

Three numbers are reported:

* Spearman correlation between evidence weight and model score on held-out
  pairs. How much the model's ranking is tracked by shared structure.
* AUROC of evidence weight used directly as a classifier. Whether the evidence
  predicts interactions at all, independent of the model.
* The same two restricted to pairs with any evidence, since a pair with none
  is uninformative rather than evidence against.

Usage::

    python -m experiments.explain_audit --data-root <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from pharmatrix.data.drugcentral import load_interaction_labels
from pharmatrix.data.hetionet import iter_compound_inchi, load_hetnet
from pharmatrix.evaluation.metrics import binary_metrics
from pharmatrix.explain.evidence import EvidenceIndex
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
    parser.add_argument("--output", type=Path, default=Path("reports/explain_audit.json"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    enable_determinism()

    hetnet = load_hetnet(next(args.data_root.glob("**/hetionet-v1.0.json.bz2")))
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

    base_graph = build_graph(hetnet)
    graph = with_interaction_edges(base_graph, split.message_passing)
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
    train(
        model,
        tensors,
        train_pairs,
        train_labels,
        validation_pairs,
        validation_labels,
        TrainingConfig(epochs=args.epochs, seed=args.seed),
    )

    # Evidence is built from the graph WITHOUT the training interaction edges.
    # Using the interaction-augmented graph would let a shared interaction
    # partner leak the label back in as "evidence".
    index = EvidenceIndex(base_graph)

    evaluated = list(split.test) + list(test_negatives.pairs)
    test_pairs = pairs_to_index(evaluated, tensors.compound_index)
    truth = np.concatenate(
        [np.ones(len(split.test), dtype=int), np.zeros(len(test_negatives.pairs), dtype=int)]
    )[: test_pairs.size(1)]
    scores = predict(model, tensors, test_pairs)
    weights = index.total_weights(evaluated[: test_pairs.size(1)])

    correlation = spearmanr(weights, scores)
    has_evidence = weights > 0.0
    report: dict[str, object] = {
        "num_pairs": len(truth),
        "pairs_with_any_evidence": int(has_evidence.sum()),
        "fraction_with_evidence": float(has_evidence.mean()),
        "spearman_evidence_vs_model": float(correlation.statistic),
        "spearman_p_value": float(correlation.pvalue),
        "evidence_weight_auroc": float(binary_metrics(truth, weights).auroc),
        "model_auroc": float(binary_metrics(truth, scores).auroc),
    }
    if has_evidence.sum() > 2:
        subset = spearmanr(weights[has_evidence], scores[has_evidence])
        report["spearman_where_evidence_exists"] = float(subset.statistic)
        if len(set(truth[has_evidence].tolist())) == 2:
            report["evidence_weight_auroc_where_evidence_exists"] = float(
                binary_metrics(truth[has_evidence], weights[has_evidence]).auroc
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for key, value in report.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
