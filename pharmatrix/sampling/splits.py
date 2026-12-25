"""Evaluation splits and negative sampling, built to not leak.

Biomedical knowledge graphs are incomplete, so two things are true at once and
both shape this module:

1. An absent interaction edge is **not** a verified non-interaction. Sampled
   negatives are *unobserved* pairs. Nothing here calls them negatives in the
   sense of established absence, and a low model score is never evidence of
   safety.
2. Interaction is symmetric and the graph is dense in places, so a split that
   looks fine can still leak — the same pair in reverse order, or a test edge
   left in the adjacency the encoder passes messages over.

The protocols implemented are the random pair split (unseen interactions between
known drugs) and the drug-disjoint split (pairs containing drugs unseen during
interaction training), which is reported separately for one and both drugs
unseen because those are different difficulties.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

Pair = tuple[str, str]


class DisjointDegree(StrEnum):
    """How many drugs of an evaluation pair were unseen in training."""

    NEITHER = "neither"
    ONE = "one"
    BOTH = "both"


@dataclass(frozen=True)
class Split:
    """One train/validation/test partition of positive pairs.

    ``message_passing`` is the edge set the graph encoder may propagate over. It
    is a separate field rather than an alias for ``train`` because keeping test
    edges out of the loss but leaving them in the adjacency is the most common
    way graph link-prediction results are inflated.
    """

    train: tuple[Pair, ...]
    validation: tuple[Pair, ...]
    test: tuple[Pair, ...]
    message_passing: tuple[Pair, ...]
    protocol: str
    seed: int
    #: Positives belonging to no fold. Under the drug-disjoint protocol a pair
    #: bridging the validation and test drug sets is dropped rather than
    #: reassigned. They are still *observed* positives, so negative sampling
    #: must exclude them: see :meth:`observed_pairs`.
    discarded: tuple[Pair, ...] = ()

    def all_pairs(self) -> set[Pair]:
        """Pairs that belong to a fold."""
        return set(self.train) | set(self.validation) | set(self.test)

    def observed_pairs(self) -> set[Pair]:
        """Every positive this split knows of, discarded ones included.

        This, not :meth:`all_pairs`, is what negative sampling must exclude: a
        discarded positive is still a known interaction, and drawing it as a
        negative would label a real interaction as a non-interaction.
        """
        return self.all_pairs() | set(self.discarded)


@dataclass
class NegativeSamples:
    """Unobserved pairs used as negatives, with the sampler that produced them."""

    pairs: tuple[Pair, ...] = ()
    strategy: str = "random"
    #: Pairs the sampler was asked for but could not supply, usually because the
    #: candidate space was exhausted. Reported rather than silently under-filled.
    shortfall: int = 0
    observed_excluded: int = field(default=0)


def canonicalise(pairs: Iterable[Pair]) -> set[Pair]:
    """Canonically order every pair and drop duplicates.

    Run before splitting. (A,B) and (B,A) are one example; if they are treated
    as two, one can be trained on and the other tested, which is a leak that no
    downstream check would catch.
    """
    canonical: set[Pair] = set()
    for drug_a, drug_b in pairs:
        if drug_a == drug_b:
            continue
        canonical.add((drug_a, drug_b) if drug_a < drug_b else (drug_b, drug_a))
    return canonical


def random_pair_split(
    positives: Iterable[Pair],
    *,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> Split:
    """Split canonical pairs at random: unseen interactions between known drugs.

    The encoder's adjacency is the training pairs only.
    """
    if not 0 < validation_fraction + test_fraction < 1:
        raise ValueError("validation and test fractions must together fall in (0, 1)")

    pairs = sorted(canonicalise(positives))
    rng = random.Random(seed)
    rng.shuffle(pairs)

    n_test = int(len(pairs) * test_fraction)
    n_validation = int(len(pairs) * validation_fraction)
    test = tuple(pairs[:n_test])
    validation = tuple(pairs[n_test : n_test + n_validation])
    train = tuple(pairs[n_test + n_validation :])

    return Split(
        train=train,
        validation=validation,
        test=test,
        message_passing=train,
        protocol="random_pair",
        seed=seed,
    )


def drug_disjoint_split(
    positives: Iterable[Pair],
    *,
    held_out_drug_fraction: float = 0.15,
    seed: int = 0,
) -> Split:
    """Hold out *drugs*, not pairs: generalisation to drugs unseen in training.

    Training keeps only pairs whose both drugs are seen. Any pair touching a
    held-out drug goes to evaluation, split between validation and test by which
    held-out drug it touches, so a held-out drug never appears in both.
    """
    pairs = sorted(canonicalise(positives))
    drugs = sorted({drug for pair in pairs for drug in pair})
    rng = random.Random(seed)
    rng.shuffle(drugs)

    n_held_out = max(1, int(len(drugs) * held_out_drug_fraction))
    held_out = drugs[:n_held_out]
    midpoint = len(held_out) // 2
    validation_drugs = set(held_out[:midpoint])
    test_drugs = set(held_out[midpoint:])

    train: list[Pair] = []
    validation: list[Pair] = []
    test: list[Pair] = []
    discarded: list[Pair] = []
    for pair in pairs:
        touches_validation = any(drug in validation_drugs for drug in pair)
        touches_test = any(drug in test_drugs for drug in pair)
        if touches_validation and touches_test:
            # A pair bridging the two held-out drug sets belongs to neither. If
            # it were assigned to test, a validation drug would appear inside a
            # test pair, so tuning on validation would contaminate the test
            # measurement. Such pairs are dropped and counted, not reassigned.
            discarded.append(pair)
        elif touches_test:
            test.append(pair)
        elif touches_validation:
            validation.append(pair)
        else:
            train.append(pair)

    # Holding out drugs is not by itself enough. A drug that was never selected
    # for holding out can still end up with no training pair, because every pair
    # it appears in touches a held-out drug. Such a drug is unseen in interaction
    # training just as surely as a deliberately held-out one, and if it appears
    # in both validation and test then tuning on validation contaminates the
    # test measurement. So the guarantee enforced here is the stronger one: no
    # drug absent from training appears in both evaluation folds. Ties are broken
    # towards validation, and the dropped pairs are counted.
    seen = {drug for pair in train for drug in pair}
    validation_unseen = {d for pair in validation for d in pair if d not in seen}
    test_unseen = {d for pair in test for d in pair if d not in seen}
    contested = validation_unseen & test_unseen
    if contested:
        kept_test = [p for p in test if not any(d in contested for d in p)]
        discarded.extend(p for p in test if any(d in contested for d in p))
        test = kept_test

    return Split(
        train=tuple(train),
        validation=tuple(validation),
        test=tuple(test),
        message_passing=tuple(train),
        protocol="drug_disjoint",
        seed=seed,
        discarded=tuple(discarded),
    )


def disjoint_degree(pair: Pair, training_drugs: set[str]) -> DisjointDegree:
    """How many of a pair's drugs were absent from interaction training."""
    unseen = sum(1 for drug in pair if drug not in training_drugs)
    if unseen == 0:
        return DisjointDegree.NEITHER
    return DisjointDegree.ONE if unseen == 1 else DisjointDegree.BOTH


def training_drugs(split: Split) -> set[str]:
    return {drug for pair in split.train for drug in pair}


def sample_negatives(
    observed: Iterable[Pair],
    candidate_drugs: Iterable[str],
    count: int,
    *,
    seed: int = 0,
    exclude: Iterable[Pair] = (),
    must_touch: set[str] | None = None,
) -> NegativeSamples:
    """Draw ``count`` unobserved pairs uniformly at random.

    ``observed`` must be every known positive across all folds, not just the
    fold being sampled for: drawing a held-out positive as a negative both
    mislabels it and reveals it.

    ``must_touch`` requires each sampled pair to contain at least one drug from
    that set, and it is **required** for a drug-disjoint fold. Every positive in
    such a fold touches a held-out drug by construction. If negatives are drawn
    from the whole population, the two classes then differ by held-out
    membership rather than by interaction: a held-out drug has no training
    degree while most other drugs do, so any degree or neighbourhood feature
    separates the classes in the wrong direction, and AUROC lands far below 0.5.
    Measured on this dataset: 100% of drug-disjoint test positives touched an
    unseen drug against 33.7% of unconstrained negatives, and baseline AUROC
    came out at 0.07 to 0.29.
    """
    observed_pairs = canonicalise(observed)
    excluded_pairs = canonicalise(exclude)
    forbidden = observed_pairs | excluded_pairs
    drugs = sorted(set(candidate_drugs))
    anchors = sorted(must_touch & set(drugs)) if must_touch else drugs
    if len(drugs) < 2 or not anchors:
        return NegativeSamples(strategy="random", shortfall=count)

    rng = random.Random(seed)
    wanted = min(count, max(0, _candidate_space(drugs, anchors, must_touch) - len(forbidden)))

    sampled: set[Pair] = set()
    # Rejection sampling: the candidate space is far larger than the number of
    # observed pairs, so collisions are rare. The attempt cap keeps a nearly
    # exhausted space from spinning.
    attempts = 0
    attempt_cap = max(1000, wanted * 50)
    while len(sampled) < wanted and attempts < attempt_cap:
        attempts += 1
        drug_a = rng.choice(anchors)
        drug_b = rng.choice(drugs)
        if drug_a == drug_b:
            continue
        pair = (drug_a, drug_b) if drug_a < drug_b else (drug_b, drug_a)
        if pair in forbidden or pair in sampled:
            continue
        sampled.add(pair)

    return NegativeSamples(
        pairs=tuple(sorted(sampled)),
        strategy="random",
        shortfall=count - len(sampled),
        observed_excluded=len(forbidden),
    )


def _candidate_space(drugs: list[str], anchors: list[str], must_touch: set[str] | None) -> int:
    """How many distinct pairs the sampler could draw from."""
    if must_touch is None:
        return len(drugs) * (len(drugs) - 1) // 2
    # Pairs with one anchor, plus pairs with both endpoints anchors counted once.
    others = len(drugs) - len(anchors)
    return len(anchors) * others + len(anchors) * (len(anchors) - 1) // 2


def sample_negatives_degree_aware(
    observed: Iterable[Pair],
    candidate_drugs: Iterable[str],
    count: int,
    *,
    seed: int = 0,
    exclude: Iterable[Pair] = (),
    must_touch: set[str] | None = None,
) -> NegativeSamples:
    """Draw unobserved pairs with probability following observed drug degree.

    Uniform sampling makes negatives disproportionately low-degree, so a model
    can separate classes by degree alone and score well without learning
    biology. Matching the degree distribution removes that shortcut. Measured
    here: the degree baseline scores AUROC 0.927 against uniform negatives on
    the random-pair split, and 0.681 against degree-aware ones.

    ``must_touch`` carries the same meaning and the same requirement as in
    :func:`sample_negatives`.
    """
    observed_pairs = canonicalise(observed)
    excluded_pairs = canonicalise(exclude)
    forbidden = observed_pairs | excluded_pairs
    drugs = sorted(set(candidate_drugs))
    anchors = sorted(must_touch & set(drugs)) if must_touch else drugs
    if len(drugs) < 2 or not anchors:
        return NegativeSamples(strategy="degree_aware", shortfall=count)

    degree: dict[str, int] = dict.fromkeys(drugs, 0)
    for drug_a, drug_b in observed_pairs:
        if drug_a in degree:
            degree[drug_a] += 1
        if drug_b in degree:
            degree[drug_b] += 1

    # Add one so a drug with no observed interaction can still be drawn.
    weights = [degree[drug] + 1 for drug in drugs]
    anchor_weights = [degree[drug] + 1 for drug in anchors]
    rng = random.Random(seed)

    wanted = min(count, max(0, _candidate_space(drugs, anchors, must_touch) - len(forbidden)))

    sampled: set[Pair] = set()
    attempts = 0
    attempt_cap = max(1000, wanted * 50)
    while len(sampled) < wanted and attempts < attempt_cap:
        attempts += 1
        drug_a = rng.choices(anchors, weights=anchor_weights, k=1)[0]
        drug_b = rng.choices(drugs, weights=weights, k=1)[0]
        if drug_a == drug_b:
            continue
        pair = (drug_a, drug_b) if drug_a < drug_b else (drug_b, drug_a)
        if pair in forbidden or pair in sampled:
            continue
        sampled.add(pair)

    return NegativeSamples(
        pairs=tuple(sorted(sampled)),
        strategy="degree_aware",
        shortfall=count - len(sampled),
        observed_excluded=len(forbidden),
    )
