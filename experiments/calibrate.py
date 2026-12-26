"""Measure and correct the calibration of the trained model.

The temperature is fitted on validation scores and every reported number comes
from test scores. Fitting and reporting on the same fold would make the result a
description of the fit.

Writes ``reports/calibration.json``.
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
from pharmatrix.evaluation.calibration import (
    adjust_base_rate,
    calibration_report,
    fit_temperature,
)
from pharmatrix.evaluation.metrics import binary_metrics
from pharmatrix.graph.hetero import build_graph, compound_feature_matrix, with_interaction_edges
from pharmatrix.molecular.features import featurize
from pharmatrix.sampling.splits import random_pair_split, sample_negatives_degree_aware
from pharmatrix.training.trainer import (
    TrainingConfig,
    build_graph_tensors,
    make_model,
    pairs_to_index,
    predict,
    train,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--output", type=Path, default=Path("reports/calibration.json"))
    args = parser.parse_args()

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

    # The rate at which real pairs carry a label, against the 1:1 rate the
    # evaluation sets are built at.
    possible_pairs = comb(len(drugs), 2)
    observed_rate = len(positives) / possible_pairs
    print(
        f"{len(positives):,} labelled pairs of {possible_pairs:,} possible "
        f"({observed_rate:.4%}); evaluation folds are built at 50%"
    )

    features = featurize(dict(iter_compound_inchi(hetnet)))
    descriptors = features.descriptors
    centred = (descriptors - descriptors.mean(axis=0)) / (descriptors.std(axis=0) + 1e-9)
    by_drug = {drug: centred[i] for i, drug in enumerate(features.drug_ids)}
    base_graph = build_graph(hetnet)

    records: list[dict[str, object]] = []
    for seed in range(args.seeds):
        split = random_pair_split(positives, seed=seed)
        observed = split.observed_pairs()
        train_negatives = sample_negatives_degree_aware(
            observed, drugs, len(split.train), seed=seed
        )
        validation_negatives = sample_negatives_degree_aware(
            observed, drugs, len(split.validation), seed=seed + 5_000
        )
        test_negatives = sample_negatives_degree_aware(
            observed, drugs, len(split.test), seed=seed + 10_000
        )

        graph = with_interaction_edges(base_graph, split.message_passing)
        matrix, mask = compound_feature_matrix(graph, by_drug)
        tensors = build_graph_tensors(graph, matrix, mask, relations=TrainingConfig().relations)

        train_pairs = pairs_to_index(
            list(split.train) + list(train_negatives.pairs), tensors.compound_index
        )
        train_labels = torch.tensor(
            [1.0] * len(split.train) + [0.0] * len(train_negatives.pairs)
        )[: train_pairs.size(1)]
        validation_pairs = pairs_to_index(
            list(split.validation) + list(validation_negatives.pairs), tensors.compound_index
        )
        validation_truth = np.concatenate(
            [
                np.ones(len(split.validation), dtype=int),
                np.zeros(len(validation_negatives.pairs), dtype=int),
            ]
        )[: validation_pairs.size(1)]
        test_pairs = pairs_to_index(
            list(split.test) + list(test_negatives.pairs), tensors.compound_index
        )
        test_truth = np.concatenate(
            [
                np.ones(len(split.test), dtype=int),
                np.zeros(len(test_negatives.pairs), dtype=int),
            ]
        )[: test_pairs.size(1)]

        model = make_model(tensors, hidden_dim=64, embedding_dim=0, seed=seed)
        train(
            model,
            tensors,
            train_pairs,
            train_labels,
            validation_pairs,
            torch.tensor(validation_truth, dtype=torch.float32),
            TrainingConfig(epochs=args.epochs, seed=seed),
        )

        validation_scores = predict(model, tensors, validation_pairs)
        test_scores = predict(model, tensors, test_pairs)

        scaler = fit_temperature(validation_truth, validation_scores)
        calibrated = scaler(test_scores)
        adjusted = adjust_base_rate(calibrated, fitted_rate=0.5, target_rate=observed_rate)

        raw_report = calibration_report(test_truth, test_scores)
        calibrated_report = calibration_report(test_truth, calibrated)
        raw_metrics = binary_metrics(test_truth, test_scores)
        calibrated_metrics = binary_metrics(test_truth, calibrated)

        print(
            f"  seed {seed}: T={scaler.temperature:.3f} | "
            f"ECE {raw_report.expected_calibration_error:.4f} -> "
            f"{calibrated_report.expected_calibration_error:.4f} | "
            f"Brier {raw_report.brier_score:.4f} -> {calibrated_report.brier_score:.4f} | "
            f"AUROC {raw_metrics.auroc:.4f} -> {calibrated_metrics.auroc:.4f}"
        )

        records.append(
            {
                "seed": seed,
                "temperature": scaler.temperature,
                "observed_rate": observed_rate,
                "uncalibrated": raw_report.as_dict(),
                "calibrated": calibrated_report.as_dict(),
                "uncalibrated_metrics": raw_metrics.as_dict(),
                "calibrated_metrics": calibrated_metrics.as_dict(),
                "mean_score_calibrated": float(calibrated.mean()),
                "mean_score_base_rate_adjusted": float(adjusted.mean()),
                "max_score_base_rate_adjusted": float(adjusted.max()),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "protocol": "random_pair",
                "negative_sampling": "degree_aware",
                "evaluation_base_rate": 0.5,
                "observed_base_rate": observed_rate,
                "num_labelled_pairs": len(positives),
                "num_possible_pairs": possible_pairs,
                "runs": records,
            },
            indent=2,
        )
    )
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
