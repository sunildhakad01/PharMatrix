"""Run the non-graph baselines and record real measurements.

Usage::

    python -m experiments.baselines --data-root <dir> --seeds 3

Writes a JSON record of every run to ``reports/baseline_results.json``. Numbers
shown in the documentation and the interface are read from that file; none are
written by hand.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from pharmatrix.data.drugcentral import load_interaction_labels
from pharmatrix.data.hetionet import iter_compound_inchi, load_hetnet
from pharmatrix.evaluation.metrics import BinaryMetrics, binary_metrics, summarise_across_seeds
from pharmatrix.models.baselines.classical import (
    DegreeBaseline,
    FeatureModelBaseline,
    MolecularSimilarityBaseline,
    PairScorer,
    RandomBaseline,
    degree_from_pairs,
    neighbours_from_pairs,
)
from pharmatrix.molecular.features import featurize
from pharmatrix.sampling.splits import (
    Split,
    drug_disjoint_split,
    random_pair_split,
    sample_negatives,
    sample_negatives_degree_aware,
    training_drugs,
)

Pair = tuple[str, str]


@dataclass
class RunRecord:
    model: str
    protocol: str
    negative_sampling: str
    seed: int
    fit_seconds: float
    metrics: dict[str, float | int]


def build_dataset(
    data_root: Path,
) -> tuple[list[Pair], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load labels, molecular descriptors and fingerprints."""
    hetnet_path = next(data_root.glob("**/hetionet-v1.0.json.bz2"))
    hetnet = load_hetnet(hetnet_path)
    compounds = {node.identifier for node in hetnet.compounds()}

    drugcentral = data_root / "drugcentral"
    labels = load_interaction_labels(
        drugcentral / "ddi.copy",
        drugcentral / "tbl_drug_class.copy",
        drugcentral / "tbl_struct2drgclass.copy",
        drugcentral / "tbl_identifier.copy",
        restrict_to=compounds,
    )

    features = featurize(dict(iter_compound_inchi(hetnet)))
    # Standardise descriptors so the linear model is not dominated by the two
    # unbounded columns (molecular weight and Bertz complexity).
    descriptors = features.descriptors
    centred = (descriptors - descriptors.mean(axis=0)) / (descriptors.std(axis=0) + 1e-9)
    vectors = {drug: centred[i] for i, drug in enumerate(features.drug_ids)}
    fingerprints = {drug: features.morgan[i] for i, drug in enumerate(features.drug_ids)}
    return [label.pair for label in labels], vectors, fingerprints


def evaluate_split(
    split: Split,
    negatives_strategy: str,
    drugs: list[str],
    vectors: dict[str, np.ndarray],
    fingerprints: dict[str, np.ndarray],
    seed: int,
) -> list[RunRecord]:
    """Train and evaluate every baseline on one split."""
    sampler = (
        sample_negatives if negatives_strategy == "uniform" else sample_negatives_degree_aware
    )
    # Negatives are drawn against every observed positive, discarded ones
    # included, so a held-out interaction is never handed back as a negative.
    observed = split.observed_pairs()

    # Each fold's negatives must come from the same drug population as its
    # positives. Under the drug-disjoint protocol every test positive touches a
    # drug unseen in training, so unconstrained negatives would differ from the
    # positives by held-out membership rather than by interaction, and the
    # classes separate on training degree in the wrong direction.
    seen = training_drugs(split)
    if split.protocol == "drug_disjoint":
        unseen_in_test = {d for pair in split.test for d in pair if d not in seen}
        train_pool = sorted(seen)
        train_anchor: set[str] | None = None
        test_pool = drugs
        test_anchor: set[str] | None = unseen_in_test
    else:
        train_pool = drugs
        train_anchor = None
        test_pool = drugs
        test_anchor = None

    train_negatives = sampler(
        observed, train_pool, len(split.train), seed=seed, must_touch=train_anchor
    )
    test_negatives = sampler(
        observed, test_pool, len(split.test), seed=seed + 10_000, must_touch=test_anchor
    )

    train_pairs = list(split.train) + list(train_negatives.pairs)
    train_labels = np.concatenate(
        [np.ones(len(split.train), dtype=int), np.zeros(len(train_negatives.pairs), dtype=int)]
    )
    test_pairs = list(split.test) + list(test_negatives.pairs)
    test_labels = np.concatenate(
        [np.ones(len(split.test), dtype=int), np.zeros(len(test_negatives.pairs), dtype=int)]
    )

    neighbours = neighbours_from_pairs(train_pairs, train_labels)
    degree = degree_from_pairs(train_pairs, train_labels)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier

    models: list[PairScorer] = [
        RandomBaseline(seed=seed),
        DegreeBaseline(),
        MolecularSimilarityBaseline(fingerprints=fingerprints),
        FeatureModelBaseline(
            estimator=LogisticRegression(max_iter=2000, random_state=seed),
            name="logistic_regression",
            drug_vectors=vectors,
            neighbours=neighbours,
            degree=degree,
        ),
        FeatureModelBaseline(
            estimator=RandomForestClassifier(
                n_estimators=200, n_jobs=-1, random_state=seed, min_samples_leaf=2
            ),
            name="random_forest",
            drug_vectors=vectors,
            neighbours=neighbours,
            degree=degree,
        ),
        FeatureModelBaseline(
            estimator=MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=400,
                random_state=seed,
                early_stopping=True,
            ),
            name="mlp",
            drug_vectors=vectors,
            neighbours=neighbours,
            degree=degree,
        ),
    ]
    try:
        from xgboost import XGBClassifier

        models.append(
            FeatureModelBaseline(
                estimator=XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=seed,
                    n_jobs=-1,
                    eval_metric="logloss",
                ),
                name="xgboost",
                drug_vectors=vectors,
                neighbours=neighbours,
                degree=degree,
            )
        )
    except ImportError:
        pass

    records: list[RunRecord] = []
    for model in models:
        started = time.perf_counter()
        model.fit(train_pairs, train_labels)
        fit_seconds = time.perf_counter() - started
        scores = model.score(test_pairs)
        records.append(
            RunRecord(
                model=model.name,
                protocol=split.protocol,
                negative_sampling=negatives_strategy,
                seed=seed,
                fit_seconds=round(fit_seconds, 3),
                metrics=binary_metrics(test_labels, scores).as_dict(),
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("reports/baseline_results.json"))
    args = parser.parse_args()

    positives, vectors, fingerprints = build_dataset(args.data_root)
    drugs = sorted({drug for pair in positives for drug in pair})
    print(f"{len(positives):,} positive pairs over {len(drugs)} drugs")

    records: list[RunRecord] = []
    for seed in range(args.seeds):
        for protocol, split in (
            ("random_pair", random_pair_split(positives, seed=seed)),
            ("drug_disjoint", drug_disjoint_split(positives, seed=seed)),
        ):
            for strategy in ("uniform", "degree_aware"):
                print(f"  seed {seed} | {protocol} | {strategy} negatives")
                records.extend(
                    evaluate_split(split, strategy, drugs, vectors, fingerprints, seed)
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                },
                "num_positives": len(positives),
                "num_drugs": len(drugs),
                "runs": [asdict(r) for r in records],
            },
            indent=2,
        )
    )
    print(f"\nwrote {args.output}")
    _print_summary(records)


def _print_summary(records: list[RunRecord]) -> None:
    for protocol in sorted({r.protocol for r in records}):
        for strategy in sorted({r.negative_sampling for r in records}):
            print(f"\n{protocol} / {strategy} negatives")
            print(f"  {'model':<22}{'AUROC':>16}{'avg precision':>22}{'AP lift':>10}")
            for model in sorted({r.model for r in records}):
                subset = [
                    BinaryMetrics(**r.metrics)  # type: ignore[arg-type]
                    for r in records
                    if r.model == model
                    and r.protocol == protocol
                    and r.negative_sampling == strategy
                ]
                if not subset:
                    continue
                auroc = summarise_across_seeds(subset, "auroc")
                ap = summarise_across_seeds(subset, "average_precision")
                lift = summarise_across_seeds(subset, "average_precision_lift")
                print(
                    f"  {model:<22}{auroc.mean:>8.4f} +/-{auroc.std:<6.4f}"
                    f"{ap.mean:>10.4f} +/-{ap.std:<6.4f}{lift.mean:>10.2f}"
                )


if __name__ == "__main__":
    main()
