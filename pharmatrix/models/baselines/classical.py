"""Non-graph baselines, implemented before any graph model.

A graph neural network only earns its complexity by beating these under the same
protocol. Two of them exist specifically to catch shortcuts:

- :class:`DegreeBaseline` scores a pair from drug degree alone. On this dataset
  positives average a drug degree of 119.2 against 36.8 for uniformly sampled
  negatives, so a model that merely reads popularity can look strong. Any
  reported improvement is measured against this, not against chance.
- :class:`RandomBaseline` fixes the floor, so an average-precision figure can be
  read against the positive rate rather than in the abstract.

Every model takes drug pairs and returns a score in [0, 1]. Features are built
from the training adjacency only; none of these may see an evaluation label.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from pharmatrix.features.pairwise import (
    Combiner,
    build_pair_matrix,
    degree_features,
    neighbour_overlap_features,
)

Pair = tuple[str, str]


class SklearnEstimator(Protocol):
    """The scikit-learn surface these baselines rely on.

    Typed as a protocol rather than ``object`` so the calls are checked, without
    depending on scikit-learn's own (partial) annotations.
    """

    def fit(self, features: np.ndarray, labels: np.ndarray) -> object: ...


class PairScorer(Protocol):
    """The interface every baseline and the graph decoder share."""

    name: str

    def fit(self, pairs: Sequence[Pair], labels: np.ndarray) -> None: ...

    def score(self, pairs: Sequence[Pair]) -> np.ndarray: ...


@dataclass
class RandomBaseline:
    """Uniform random scores. The floor every other number is read against."""

    seed: int = 0
    name: str = "random"

    def fit(self, pairs: Sequence[Pair], labels: np.ndarray) -> None:
        del pairs, labels  # nothing to learn, by design

    def score(self, pairs: Sequence[Pair]) -> np.ndarray:
        return np.random.default_rng(self.seed).random(len(pairs))


@dataclass
class DegreeBaseline:
    """Score a pair by its drugs' degree in the training interaction graph.

    Deliberately crude: it encodes "popular drugs interact with everything". It
    is reported because a graph model can reproduce this signal without learning
    any biology, and because incompleteness in the label source correlates with
    degree — a well-studied drug has more recorded interactions.
    """

    name: str = "degree"
    _degree: dict[str, int] = field(default_factory=dict, repr=False)
    _scale: float = field(default=1.0, repr=False)

    def fit(self, pairs: Sequence[Pair], labels: np.ndarray) -> None:
        self._degree = {}
        for (drug_a, drug_b), label in zip(pairs, labels, strict=True):
            if label <= 0:
                continue
            self._degree[drug_a] = self._degree.get(drug_a, 0) + 1
            self._degree[drug_b] = self._degree.get(drug_b, 0) + 1
        highest = max(self._degree.values(), default=1)
        self._scale = float(highest * highest) or 1.0

    def score(self, pairs: Sequence[Pair]) -> np.ndarray:
        raw = np.array(
            [self._degree.get(a, 0) * self._degree.get(b, 0) for a, b in pairs], dtype=float
        )
        clipped: np.ndarray = np.clip(raw / self._scale, 0.0, 1.0)
        return clipped


@dataclass
class MolecularSimilarityBaseline:
    """Score a pair by the Tanimoto similarity of its drugs' fingerprints.

    This tests the hypothesis that structurally similar drugs interact. It is a
    baseline, not a claim: structural similarity alone does not establish
    interaction risk, and the result is expected to be weak.
    """

    fingerprints: dict[str, np.ndarray]
    name: str = "molecular_similarity"

    def fit(self, pairs: Sequence[Pair], labels: np.ndarray) -> None:
        del pairs, labels  # similarity is fixed by chemistry

    def score(self, pairs: Sequence[Pair]) -> np.ndarray:
        scores = np.zeros(len(pairs), dtype=float)
        for position, (drug_a, drug_b) in enumerate(pairs):
            left = self.fingerprints.get(drug_a)
            right = self.fingerprints.get(drug_b)
            if left is None or right is None:
                continue
            both = int(np.count_nonzero(left & right))
            if both:
                scores[position] = both / int(np.count_nonzero(left | right))
        return scores


@dataclass
class FeatureModelBaseline:
    """A scikit-learn style estimator over symmetric pairwise features.

    The feature blocks are assembled here rather than by the caller so that every
    estimator sees the same representation and the comparison is about the
    estimator. ``neighbours`` and ``degree`` must be derived from the training
    adjacency.
    """

    estimator: SklearnEstimator
    name: str
    drug_vectors: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    neighbours: dict[str, set[str]] = field(default_factory=dict, repr=False)
    degree: dict[str, int] = field(default_factory=dict, repr=False)
    combiners: tuple[Combiner, ...] = (Combiner.PRODUCT, Combiner.ABSOLUTE_DIFFERENCE)

    def _matrix(self, pairs: Sequence[Pair]) -> np.ndarray:
        blocks = [build_pair_matrix(pairs, self.drug_vectors, self.combiners)]
        if self.neighbours:
            blocks.append(neighbour_overlap_features(pairs, self.neighbours))
        if self.degree:
            blocks.append(degree_features(pairs, self.degree))
        return np.hstack([b for b in blocks if b.size or b.shape[0] == len(pairs)])

    def fit(self, pairs: Sequence[Pair], labels: np.ndarray) -> None:
        self.estimator.fit(self._matrix(pairs), np.asarray(labels).ravel())

    def score(self, pairs: Sequence[Pair]) -> np.ndarray:
        matrix = self._matrix(pairs)
        probabilities = getattr(self.estimator, "predict_proba", None)
        if probabilities is not None:
            positive_column: np.ndarray = np.asarray(probabilities(matrix))[:, 1]
            return positive_column
        decision = getattr(self.estimator, "decision_function", None)
        if decision is None:
            raise TypeError(
                f"{type(self.estimator).__name__} exposes neither predict_proba nor "
                "decision_function, so it cannot produce a score"
            )
        # Map an unbounded decision value into [0, 1]. This is a monotone
        # squashing, not a calibration: it preserves ranking, so AUROC is
        # unaffected, but the result must not be read as a probability.
        raw = np.asarray(decision(matrix), dtype=np.float64)
        squashed: np.ndarray = 1.0 / (1.0 + np.exp(-raw))
        return squashed


def neighbours_from_pairs(pairs: Sequence[Pair], labels: np.ndarray) -> dict[str, set[str]]:
    """Adjacency from positive training pairs only.

    Negatives are unobserved, not verified absences, so they contribute no edge.
    """
    adjacency: dict[str, set[str]] = {}
    for (drug_a, drug_b), label in zip(pairs, labels, strict=True):
        if label <= 0:
            continue
        adjacency.setdefault(drug_a, set()).add(drug_b)
        adjacency.setdefault(drug_b, set()).add(drug_a)
    return adjacency


def degree_from_pairs(pairs: Sequence[Pair], labels: np.ndarray) -> dict[str, int]:
    return {drug: len(ns) for drug, ns in neighbours_from_pairs(pairs, labels).items()}
