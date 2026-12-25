"""Baseline and pairwise-feature tests.

The symmetry tests matter most: binary interaction is a symmetric relation, so a
model that scores (A,B) differently from (B,A) has learned an artefact of
identifier ordering.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from pharmatrix.features.pairwise import (
    Combiner,
    build_pair_matrix,
    combine,
    degree_features,
    neighbour_overlap_features,
    pairs_with_features,
)
from pharmatrix.models.baselines.classical import (
    DegreeBaseline,
    FeatureModelBaseline,
    MolecularSimilarityBaseline,
    PairScorer,
    RandomBaseline,
    degree_from_pairs,
    neighbours_from_pairs,
)

RNG = np.random.default_rng(0)


@pytest.fixture
def vectors() -> dict[str, np.ndarray]:
    return {f"DB{i}": RNG.normal(size=8).astype(np.float32) for i in range(12)}


@pytest.fixture
def training_data() -> tuple[list[tuple[str, str]], np.ndarray]:
    positives = [("DB0", "DB1"), ("DB1", "DB2"), ("DB2", "DB3"), ("DB0", "DB3")]
    negatives = [("DB4", "DB5"), ("DB6", "DB7"), ("DB8", "DB9"), ("DB5", "DB8")]
    pairs = positives + negatives
    labels = np.array([1] * len(positives) + [0] * len(negatives))
    return pairs, labels


# --- symmetry ---------------------------------------------------------------


@pytest.mark.parametrize("combiner", list(Combiner))
def test_every_combiner_is_symmetric(combiner: Combiner) -> None:
    left = RNG.normal(size=16).astype(np.float32)
    right = RNG.normal(size=16).astype(np.float32)

    assert np.allclose(combine(left, right, combiner), combine(right, left, combiner))


def test_concat_sorted_is_symmetric_for_identical_vectors() -> None:
    vector = RNG.normal(size=8).astype(np.float32)

    assert np.allclose(
        combine(vector, vector, Combiner.CONCAT_SORTED),
        np.concatenate([vector, vector]),
    )


def test_pair_matrix_is_row_identical_under_reversal(vectors: dict[str, np.ndarray]) -> None:
    forward = build_pair_matrix([("DB0", "DB1")], vectors, list(Combiner))
    backward = build_pair_matrix([("DB1", "DB0")], vectors, list(Combiner))

    assert np.allclose(forward, backward)


def test_feature_model_scores_a_pair_the_same_in_either_order(
    vectors: dict[str, np.ndarray], training_data: tuple[list[tuple[str, str]], np.ndarray]
) -> None:
    pairs, labels = training_data
    model = FeatureModelBaseline(
        estimator=LogisticRegression(max_iter=500, random_state=0),
        name="logistic_regression",
        drug_vectors=vectors,
        neighbours=neighbours_from_pairs(pairs, labels),
        degree=degree_from_pairs(pairs, labels),
    )
    model.fit(pairs, labels)

    assert model.score([("DB0", "DB5")])[0] == pytest.approx(model.score([("DB5", "DB0")])[0])


# --- feature blocks ---------------------------------------------------------


def test_neighbour_overlap_counts_shared_neighbours() -> None:
    neighbours = {"DB0": {"DB2", "DB3"}, "DB1": {"DB2", "DB4"}}
    rows = neighbour_overlap_features([("DB0", "DB1")], neighbours)

    assert rows[0][0] == 1.0  # one shared neighbour, DB2
    assert rows[0][1] == pytest.approx(1 / 3)  # Jaccard over {DB2,DB3,DB4}


def test_neighbour_overlap_of_unknown_drug_is_zero() -> None:
    rows = neighbour_overlap_features([("DB0", "DB_absent")], {"DB0": {"DB2"}})

    assert np.allclose(rows[0], 0.0)


def test_degree_features_are_symmetric() -> None:
    degrees = {"DB0": 5, "DB1": 2}
    forward = degree_features([("DB0", "DB1")], degrees)
    backward = degree_features([("DB1", "DB0")], degrees)

    assert np.allclose(forward, backward)
    assert forward[0][0] == 7.0
    assert forward[0][1] == 2.0


def test_adjacency_is_built_from_positives_only() -> None:
    """Negatives are unobserved pairs, so they contribute no edge."""
    pairs = [("DB0", "DB1"), ("DB2", "DB3")]
    labels = np.array([1, 0])
    adjacency = neighbours_from_pairs(pairs, labels)

    assert adjacency == {"DB0": {"DB1"}, "DB1": {"DB0"}}
    assert "DB2" not in adjacency


def test_pairs_with_features_filters_unknown_drugs(vectors: dict[str, np.ndarray]) -> None:
    kept = pairs_with_features([("DB0", "DB1"), ("DB0", "DB_absent")], vectors)

    assert kept == [("DB0", "DB1")]


# --- the baselines themselves -----------------------------------------------


def test_degree_baseline_learns_only_from_positive_pairs(
    training_data: tuple[list[tuple[str, str]], np.ndarray],
) -> None:
    pairs, labels = training_data
    model = DegreeBaseline()
    model.fit(pairs, labels)

    # DB0 and DB1 appear in positives; DB4 only in negatives.
    assert model.score([("DB0", "DB1")])[0] > model.score([("DB4", "DB5")])[0]


def test_degree_baseline_scores_unseen_drugs_as_zero(
    training_data: tuple[list[tuple[str, str]], np.ndarray],
) -> None:
    """Why the degree baseline is exactly 0.5 AUROC on a drug-disjoint fold."""
    pairs, labels = training_data
    model = DegreeBaseline()
    model.fit(pairs, labels)

    assert model.score([("DB_new_a", "DB_new_b")])[0] == 0.0


def test_scores_stay_within_the_unit_interval(
    vectors: dict[str, np.ndarray], training_data: tuple[list[tuple[str, str]], np.ndarray]
) -> None:
    pairs, labels = training_data
    fingerprints = {d: (RNG.random(64) > 0.5).astype(np.uint8) for d in vectors}
    models: list[PairScorer] = [
        RandomBaseline(seed=0),
        DegreeBaseline(),
        MolecularSimilarityBaseline(fingerprints=fingerprints),
        FeatureModelBaseline(
            estimator=LogisticRegression(max_iter=500, random_state=0),
            name="logistic_regression",
            drug_vectors=vectors,
            neighbours=neighbours_from_pairs(pairs, labels),
            degree=degree_from_pairs(pairs, labels),
        ),
    ]
    for model in models:
        model.fit(pairs, labels)
        scores = model.score(pairs)
        assert scores.shape == (len(pairs),)
        assert np.all((scores >= 0.0) & (scores <= 1.0)), model.name


def test_molecular_similarity_is_one_for_a_drug_against_itself() -> None:
    fingerprint = np.array([1, 0, 1, 1], dtype=np.uint8)
    model = MolecularSimilarityBaseline(fingerprints={"DB0": fingerprint, "DB1": fingerprint})

    assert model.score([("DB0", "DB1")])[0] == pytest.approx(1.0)


def test_molecular_similarity_of_unknown_drug_is_zero() -> None:
    model = MolecularSimilarityBaseline(
        fingerprints={"DB0": np.array([1, 1, 0], dtype=np.uint8)}
    )

    assert model.score([("DB0", "DB_absent")])[0] == 0.0
