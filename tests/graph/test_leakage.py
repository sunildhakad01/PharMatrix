"""Leakage detection.

These are the tests the project is least allowed to have fail. Each one targets
a specific way a graph link-prediction result gets inflated, and the failure mode
is named in the test so a future change that reintroduces it is recognisable.
"""

from __future__ import annotations

import pytest

from pharmatrix.data.drugcentral import canonical_pair
from pharmatrix.sampling.splits import (
    DisjointDegree,
    canonicalise,
    disjoint_degree,
    drug_disjoint_split,
    random_pair_split,
    sample_negatives,
    sample_negatives_degree_aware,
    training_drugs,
)


def _pairs(count: int = 400, drugs: int = 60) -> list[tuple[str, str]]:
    """A deterministic synthetic positive set."""
    out: list[tuple[str, str]] = []
    for i in range(count):
        a = f"DB{i % drugs:04d}"
        b = f"DB{(i * 7 + 3) % drugs:04d}"
        if a != b:
            out.append((a, b))
    return out


# --- canonicalisation ------------------------------------------------------


def test_reverse_order_is_the_same_pair() -> None:
    assert canonical_pair("DB2", "DB1") == canonical_pair("DB1", "DB2")


def test_canonicalise_collapses_reversed_duplicates() -> None:
    # The leak: (A,B) in train and (B,A) in test look like different examples.
    assert canonicalise([("DB2", "DB1"), ("DB1", "DB2")]) == {("DB1", "DB2")}


def test_self_pairs_are_dropped() -> None:
    assert canonicalise([("DB1", "DB1")]) == set()
    with pytest.raises(ValueError, match="cannot pair with itself"):
        canonical_pair("DB1", "DB1")


# --- the folds are actually disjoint ---------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_random_split_folds_do_not_overlap(seed: int) -> None:
    split = random_pair_split(_pairs(), seed=seed)

    assert set(split.train).isdisjoint(split.validation)
    assert set(split.train).isdisjoint(split.test)
    assert set(split.validation).isdisjoint(split.test)


def test_random_split_preserves_every_pair_exactly_once() -> None:
    positives = _pairs()
    split = random_pair_split(positives, seed=0)

    expected = canonicalise(positives)
    assert split.all_pairs() == expected
    assert len(split.train) + len(split.validation) + len(split.test) == len(expected)


def test_random_split_is_reproducible_under_seed() -> None:
    assert random_pair_split(_pairs(), seed=3).test == random_pair_split(_pairs(), seed=3).test


def test_split_rejects_impossible_fractions() -> None:
    with pytest.raises(ValueError, match="fall in"):
        random_pair_split(_pairs(), validation_fraction=0.7, test_fraction=0.5)


# --- the encoder must not see evaluation edges ------------------------------


@pytest.mark.parametrize("seed", [0, 2, 11])
def test_message_passing_graph_excludes_held_out_edges(seed: int) -> None:
    """The headline leak: test edges kept out of the loss but left in the graph."""
    split = random_pair_split(_pairs(), seed=seed)
    adjacency = set(split.message_passing)

    assert adjacency.isdisjoint(split.validation)
    assert adjacency.isdisjoint(split.test)


def test_message_passing_graph_excludes_reversed_held_out_edges() -> None:
    # Reversal is the subtle form: the edge is "absent" but its mirror is not.
    split = random_pair_split(_pairs(), seed=0)
    adjacency = set(split.message_passing)
    reversed_held_out = {(b, a) for a, b in split.test + split.validation}

    assert adjacency.isdisjoint(reversed_held_out)


def test_drug_disjoint_message_passing_excludes_held_out_edges() -> None:
    split = drug_disjoint_split(_pairs(), seed=0)
    adjacency = set(split.message_passing)

    assert adjacency.isdisjoint(split.validation)
    assert adjacency.isdisjoint(split.test)


# --- drug-disjoint really is drug-disjoint ----------------------------------


@pytest.mark.parametrize("seed", [0, 4, 9])
def test_held_out_drugs_are_absent_from_training(seed: int) -> None:
    split = drug_disjoint_split(_pairs(), seed=seed)
    seen = training_drugs(split)

    for pair in split.test:
        assert any(drug not in seen for drug in pair), (
            f"test pair {pair} has both drugs in training: not drug-disjoint"
        )


def test_disjoint_degree_distinguishes_one_from_both_unseen() -> None:
    seen = {"DB1", "DB2"}

    assert disjoint_degree(("DB1", "DB2"), seen) is DisjointDegree.NEITHER
    assert disjoint_degree(("DB1", "DB9"), seen) is DisjointDegree.ONE
    assert disjoint_degree(("DB8", "DB9"), seen) is DisjointDegree.BOTH


def test_a_held_out_drug_is_not_in_both_validation_and_test() -> None:
    split = drug_disjoint_split(_pairs(), seed=0)
    seen = training_drugs(split)
    validation_unseen = {d for p in split.validation for d in p if d not in seen}
    test_unseen = {d for p in split.test for d in p if d not in seen}

    assert validation_unseen.isdisjoint(test_unseen)


# --- negative sampling ------------------------------------------------------


def test_negatives_never_include_a_known_positive() -> None:
    """Drawing a held-out positive as a negative mislabels and reveals it."""
    positives = _pairs()
    drugs = sorted({d for p in positives for d in p})
    negatives = sample_negatives(positives, drugs, 200, seed=0)

    assert set(negatives.pairs).isdisjoint(canonicalise(positives))


def test_negatives_exclude_held_out_positives_not_just_training_ones() -> None:
    positives = _pairs()
    split = random_pair_split(positives, seed=0)
    drugs = sorted({d for p in positives for d in p})

    # Sampling against the training fold alone is the mistake; the full observed
    # set is what must be excluded.
    negatives = sample_negatives(split.all_pairs(), drugs, 200, seed=0)

    assert set(negatives.pairs).isdisjoint(split.test)
    assert set(negatives.pairs).isdisjoint(split.validation)


def test_negatives_are_canonical_and_unique() -> None:
    positives = _pairs()
    drugs = sorted({d for p in positives for d in p})
    negatives = sample_negatives(positives, drugs, 150, seed=1)

    assert all(a < b for a, b in negatives.pairs)
    assert len(set(negatives.pairs)) == len(negatives.pairs)


def test_negative_sampler_reports_shortfall_instead_of_under_filling() -> None:
    # Three drugs give only three possible pairs; asking for 50 cannot be met.
    drugs = ["DB1", "DB2", "DB3"]
    negatives = sample_negatives([("DB1", "DB2")], drugs, 50, seed=0)

    assert len(negatives.pairs) == 2
    assert negatives.shortfall == 48


def test_degree_aware_sampler_also_excludes_positives() -> None:
    positives = _pairs()
    drugs = sorted({d for p in positives for d in p})
    negatives = sample_negatives_degree_aware(positives, drugs, 200, seed=0)

    assert set(negatives.pairs).isdisjoint(canonicalise(positives))
    assert negatives.strategy == "degree_aware"
    assert all(a < b for a, b in negatives.pairs)


def test_degree_aware_sampling_raises_mean_negative_degree() -> None:
    """Uniform negatives skew low-degree, letting degree alone separate classes."""
    positives = _pairs()
    drugs = sorted({d for p in positives for d in p})
    degree: dict[str, int] = dict.fromkeys(drugs, 0)
    for a, b in canonicalise(positives):
        degree[a] += 1
        degree[b] += 1

    uniform = sample_negatives(positives, drugs, 300, seed=0)
    weighted = sample_negatives_degree_aware(positives, drugs, 300, seed=0)

    def mean_degree(pairs: tuple[tuple[str, str], ...]) -> float:
        return sum(degree[d] for p in pairs for d in p) / (2 * len(pairs))

    assert mean_degree(weighted.pairs) > mean_degree(uniform.pairs)


def test_samplers_are_reproducible_under_seed() -> None:
    positives = _pairs()
    drugs = sorted({d for p in positives for d in p})

    assert (
        sample_negatives(positives, drugs, 100, seed=5).pairs
        == sample_negatives(positives, drugs, 100, seed=5).pairs
    )


def test_bridging_pairs_are_discarded_not_reassigned() -> None:
    """A pair joining the validation and test drug sets belongs to neither."""
    split = drug_disjoint_split(_pairs(), seed=0)
    seen = training_drugs(split)
    validation_unseen = {d for p in split.validation for d in p if d not in seen}
    test_unseen = {d for p in split.test for d in p if d not in seen}

    for pair in split.discarded:
        assert any(d in validation_unseen or d in test_unseen for d in pair)
    assert set(split.discarded).isdisjoint(split.all_pairs())


def test_discarded_positives_are_still_excluded_from_negatives() -> None:
    """A discarded positive is still a known interaction, not a negative."""
    positives = _pairs()
    split = drug_disjoint_split(positives, seed=0)
    drugs = sorted({d for p in positives for d in p})

    negatives = sample_negatives(split.observed_pairs(), drugs, 200, seed=0)

    assert set(negatives.pairs).isdisjoint(split.discarded)
    assert set(negatives.pairs).isdisjoint(canonicalise(positives))


def test_no_positive_is_lost_without_being_accounted_for() -> None:
    positives = _pairs()
    split = drug_disjoint_split(positives, seed=0)

    assert split.observed_pairs() == canonicalise(positives)


# --- negative population matching ------------------------------------------


def test_must_touch_restricts_negatives_to_the_anchor_population() -> None:
    positives = _pairs()
    drugs = sorted({d for p in positives for d in p})
    anchors = set(drugs[:10])

    negatives = sample_negatives(positives, drugs, 100, seed=0, must_touch=anchors)

    assert negatives.pairs
    for pair in negatives.pairs:
        assert any(d in anchors for d in pair)


def test_degree_aware_must_touch_also_restricts() -> None:
    positives = _pairs()
    drugs = sorted({d for p in positives for d in p})
    anchors = set(drugs[:10])

    negatives = sample_negatives_degree_aware(positives, drugs, 100, seed=0, must_touch=anchors)

    for pair in negatives.pairs:
        assert any(d in anchors for d in pair)


def test_drug_disjoint_negatives_match_the_positive_population() -> None:
    """Every disjoint-fold positive touches an unseen drug; negatives must too.

    Otherwise the classes differ by held-out membership rather than by
    interaction, and training-degree features separate them backwards.
    """
    positives = _pairs()
    split = drug_disjoint_split(positives, seed=0)
    seen = training_drugs(split)
    unseen_in_test = {d for p in split.test for d in p if d not in seen}
    drugs = sorted({d for p in positives for d in p})

    negatives = sample_negatives(
        split.observed_pairs(), drugs, len(split.test), seed=1, must_touch=unseen_in_test
    )

    positive_rate = sum(1 for p in split.test if any(d in unseen_in_test for d in p)) / len(
        split.test
    )
    negative_rate = sum(
        1 for p in negatives.pairs if any(d in unseen_in_test for d in p)
    ) / len(negatives.pairs)
    assert positive_rate == 1.0
    assert negative_rate == 1.0


def test_must_touch_with_no_usable_anchor_reports_shortfall() -> None:
    negatives = sample_negatives(
        [("DB1", "DB2")], ["DB1", "DB2"], 10, seed=0, must_touch={"DB_absent"}
    )

    assert negatives.pairs == ()
    assert negatives.shortfall == 10
