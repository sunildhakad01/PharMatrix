"""Calibration of predicted scores.

A ranking metric says whether positives are scored above negatives. It says
nothing about whether 0.8 means anything. Calibration asks the second question,
and for this project the answer carries a caveat large enough that the caveat is
part of the result.

**What a calibrated score here does and does not mean.** The evaluation sets are
built with one sampled negative per positive, so the base rate is 1:1 by
construction. Real drug pairs are nothing like 1:1: of 833 drugs there are
346,528 possible pairs and 16,864 are labelled, so the observed rate is about
4.9%. A model calibrated against the 1:1 evaluation set therefore produces
probabilities conditional on that design, not probabilities that a pair
interacts. :func:`adjust_base_rate` converts between the two under a stated
prevalence, which is the only honest way to show the second number.

Negatives are also unobserved pairs, not verified non-interactions, so even the
adjusted figure is an upper bound on how wrong a confident positive is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Default bin count for reliability diagrams. Ten is conventional and keeps
#: roughly 300 points per bin at the size of these evaluation folds.
DEFAULT_BINS = 10


@dataclass(frozen=True)
class ReliabilityBin:
    """One bin of a reliability diagram."""

    lower: float
    upper: float
    count: int
    mean_score: float
    observed_rate: float

    @property
    def gap(self) -> float:
        """Signed calibration error: positive when the model is overconfident."""
        return self.mean_score - self.observed_rate

    def as_dict(self) -> dict[str, float | int]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "count": self.count,
            "mean_score": self.mean_score,
            "observed_rate": self.observed_rate,
            "gap": self.gap,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Calibration of one set of scores."""

    expected_calibration_error: float
    maximum_calibration_error: float
    brier_score: float
    #: Brier decomposition. reliability is lower-is-better; resolution is
    #: higher-is-better; uncertainty depends only on the labels.
    reliability: float
    resolution: float
    uncertainty: float
    mean_score: float
    observed_rate: float
    bins: tuple[ReliabilityBin, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        return {
            "expected_calibration_error": self.expected_calibration_error,
            "maximum_calibration_error": self.maximum_calibration_error,
            "brier_score": self.brier_score,
            "reliability": self.reliability,
            "resolution": self.resolution,
            "uncertainty": self.uncertainty,
            "mean_score": self.mean_score,
            "observed_rate": self.observed_rate,
            "bins": [b.as_dict() for b in self.bins],
        }


def reliability_bins(
    y_true: np.ndarray, y_score: np.ndarray, *, bins: int = DEFAULT_BINS
) -> tuple[ReliabilityBin, ...]:
    """Bin scores by confidence and compare with the observed positive rate.

    Empty bins are omitted rather than reported as perfectly calibrated, which
    is what recording a gap of zero for them would imply.
    """
    truth = np.asarray(y_true).astype(float).ravel()
    scores = np.clip(np.asarray(y_score).astype(float).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    # The last bin is closed on the right so a score of exactly 1.0 is counted.
    indices = np.clip(np.digitize(scores, edges[1:-1], right=False), 0, bins - 1)

    out: list[ReliabilityBin] = []
    for b in range(bins):
        mask = indices == b
        count = int(mask.sum())
        if count == 0:
            continue
        out.append(
            ReliabilityBin(
                lower=float(edges[b]),
                upper=float(edges[b + 1]),
                count=count,
                mean_score=float(scores[mask].mean()),
                observed_rate=float(truth[mask].mean()),
            )
        )
    return tuple(out)


def calibration_report(
    y_true: np.ndarray, y_score: np.ndarray, *, bins: int = DEFAULT_BINS
) -> CalibrationReport:
    """Summarise how well scores match observed frequencies."""
    truth = np.asarray(y_true).astype(float).ravel()
    scores = np.clip(np.asarray(y_score).astype(float).ravel(), 0.0, 1.0)
    if truth.size == 0:
        raise ValueError("calibration needs at least one observation")

    binned = reliability_bins(truth, scores, bins=bins)
    total = float(truth.size)
    weights = np.array([b.count / total for b in binned])
    gaps = np.array([abs(b.gap) for b in binned])

    base_rate = float(truth.mean())
    # Murphy's decomposition: Brier = reliability - resolution + uncertainty.
    reliability = float(
        sum(
            w * (b.mean_score - b.observed_rate) ** 2
            for w, b in zip(weights, binned, strict=True)
        )
    )
    resolution = float(
        sum(
            w * (b.observed_rate - base_rate) ** 2 for w, b in zip(weights, binned, strict=True)
        )
    )

    return CalibrationReport(
        expected_calibration_error=float((weights * gaps).sum()) if binned else 0.0,
        maximum_calibration_error=float(gaps.max()) if binned else 0.0,
        brier_score=float(np.mean((scores - truth) ** 2)),
        reliability=reliability,
        resolution=resolution,
        uncertainty=float(base_rate * (1.0 - base_rate)),
        mean_score=float(scores.mean()),
        observed_rate=base_rate,
        bins=binned,
    )


def _logit(p: np.ndarray, epsilon: float = 1e-7) -> np.ndarray:
    clipped = np.clip(p, epsilon, 1.0 - epsilon)
    transformed: np.ndarray = np.log(clipped / (1.0 - clipped))
    return transformed


@dataclass(frozen=True)
class TemperatureScaler:
    """Single-parameter calibration: divide the logit by a temperature.

    Temperature scaling cannot change the ranking, so AUROC is untouched by
    construction. That is the reason to prefer it here: it fixes confidence
    without quietly altering which pairs the interface puts at the top.
    """

    temperature: float

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        adjusted: np.ndarray = 1.0 / (
            1.0 + np.exp(-_logit(np.asarray(scores)) / self.temperature)
        )
        return adjusted

    def as_dict(self) -> dict[str, object]:
        return {"method": "temperature", "temperature": self.temperature}


def fit_temperature(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    lower: float = 0.05,
    upper: float = 20.0,
    steps: int = 400,
) -> TemperatureScaler:
    """Choose the temperature minimising negative log likelihood.

    Fitted by scanning a log-spaced grid rather than by gradient descent: the
    objective is one-dimensional and smooth, the grid is reproducible with no
    optimiser state, and 400 points resolve the temperature far more finely than
    the quantity is identified by a few thousand validation points.

    Must be fitted on validation scores. Fitting on test would make the reported
    calibration a description of the fit rather than a measurement.
    """
    truth = np.asarray(y_true).astype(float).ravel()
    logits = _logit(np.asarray(y_score).astype(float).ravel())
    if truth.size == 0:
        raise ValueError("fitting a temperature needs at least one observation")

    grid = np.geomspace(lower, upper, steps)
    best_temperature = 1.0
    best_loss = np.inf
    for temperature in grid:
        probabilities = 1.0 / (1.0 + np.exp(-logits / temperature))
        probabilities = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
        loss = float(
            -np.mean(
                truth * np.log(probabilities) + (1.0 - truth) * np.log(1.0 - probabilities)
            )
        )
        if loss < best_loss:
            best_loss = loss
            best_temperature = float(temperature)
    return TemperatureScaler(temperature=best_temperature)


def adjust_base_rate(
    scores: np.ndarray, *, fitted_rate: float, target_rate: float
) -> np.ndarray:
    """Re-express probabilities under a different prevalence.

    A model calibrated on a 1:1 evaluation set reports P(positive | balanced
    sampling). The quantity a reader cares about is P(positive) at the rate
    pairs actually carry labels. Under the usual assumption that the score
    distributions within each class are unchanged by the sampling, the prior
    correction is a constant shift in log odds.

    This assumption is not free: the sampler draws negatives degree-aware rather
    than uniformly at random, so the sampled negatives are not a random draw
    from all unobserved pairs. The adjusted number is an estimate, and it is
    reported alongside the unadjusted one rather than replacing it.
    """
    if not 0.0 < fitted_rate < 1.0 or not 0.0 < target_rate < 1.0:
        raise ValueError("both rates must lie strictly between 0 and 1")
    shift = np.log(target_rate / (1.0 - target_rate)) - np.log(
        fitted_rate / (1.0 - fitted_rate)
    )
    adjusted: np.ndarray = 1.0 / (1.0 + np.exp(-(_logit(np.asarray(scores)) + shift)))
    return adjusted
