"""Evaluation metrics for interaction prediction.

Accuracy is deliberately absent from the headline set. Interaction labels are
imbalanced and the negatives are *unobserved* rather than verified, so accuracy
is both easy to inflate and hard to interpret. AUROC, average precision and MCC
are reported instead, with the positive rate alongside so average precision can
be read against its own baseline.

Average precision is used rather than a trapezoidal PR-AUC: interpolating
between precision-recall points overestimates the area, and scikit-learn's
``average_precision_score`` is the step-wise estimate.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class BinaryMetrics:
    """Threshold-free and thresholded metrics for one evaluation set."""

    num_examples: int
    num_positives: int
    positive_rate: float
    auroc: float
    average_precision: float
    #: average_precision divided by the positive rate: 1.0 means no better than
    #: predicting the base rate, whatever the raw average precision looks like.
    average_precision_lift: float
    precision: float
    recall: float
    f1: float
    matthews_corrcoef: float
    balanced_accuracy: float
    brier_score: float
    threshold: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def binary_metrics(
    y_true: np.ndarray, y_score: np.ndarray, *, threshold: float = 0.5
) -> BinaryMetrics:
    """Compute the metric set for binary interaction prediction.

    ``y_score`` is expected to be a probability or a calibrated score in [0, 1];
    the threshold-free metrics tolerate any monotone score, but the Brier score
    does not, so pass calibrated values if it is to mean anything.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} labels, {y_score.shape} scores")
    if y_true.size == 0:
        raise ValueError("cannot compute metrics on an empty evaluation set")

    positives = int(y_true.sum())
    positive_rate = positives / y_true.size
    y_pred = (y_score >= threshold).astype(int)

    # A single-class evaluation set makes the ranking metrics undefined. That is
    # a real condition in drug-disjoint folds, so it is reported as NaN rather
    # than crashing or silently returning 0.5.
    single_class = positives == 0 or positives == y_true.size
    auroc = math.nan if single_class else float(roc_auc_score(y_true, y_score))
    average_precision = (
        math.nan if single_class else float(average_precision_score(y_true, y_score))
    )
    lift = (
        math.nan
        if single_class or positive_rate == 0
        else float(average_precision / positive_rate)
    )

    return BinaryMetrics(
        num_examples=int(y_true.size),
        num_positives=positives,
        positive_rate=float(positive_rate),
        auroc=auroc,
        average_precision=average_precision,
        average_precision_lift=lift,
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        matthews_corrcoef=float(matthews_corrcoef(y_true, y_pred))
        if not single_class
        else math.nan,
        balanced_accuracy=(
            math.nan if single_class else float(balanced_accuracy_score(y_true, y_pred))
        ),
        brier_score=float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0))),
        threshold=threshold,
    )


@dataclass(frozen=True)
class SeedSummary:
    """Mean and standard deviation of one metric across random seeds."""

    metric: str
    mean: float
    std: float
    seeds: int

    def __str__(self) -> str:
        return f"{self.metric}: {self.mean:.4f} +/- {self.std:.4f} (n={self.seeds})"


def summarise_across_seeds(results: list[BinaryMetrics], metric: str) -> SeedSummary:
    """Aggregate one metric over repeated runs.

    A single run's metric is not a result. Reporting the spread is what makes a
    difference between two models interpretable, so this returns the standard
    deviation alongside the mean and never just the best run.
    """
    if not results:
        raise ValueError("no results to summarise")
    values = np.array([getattr(r, metric) for r in results], dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return SeedSummary(metric=metric, mean=math.nan, std=math.nan, seeds=0)
    return SeedSummary(
        metric=metric,
        mean=float(finite.mean()),
        std=float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        seeds=int(finite.size),
    )
