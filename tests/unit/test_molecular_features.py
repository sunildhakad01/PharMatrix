"""Molecular feature tests.

These use a handful of hand-written InChI strings rather than the Hetionet
archive, so they run in milliseconds and need no download.
"""

from __future__ import annotations

import numpy as np
import pytest

from pharmatrix.molecular.features import (
    DESCRIPTOR_NAMES,
    MACCS_BITS,
    MORGAN_BITS,
    featurize,
    tanimoto,
    tanimoto_matrix,
)

CAFFEINE = "InChI=1S/C8H10N4O2/c1-10-4-9-6-5(10)7(13)12(3)8(14)11(6)2/h4H,1-3H3"
PARACETAMOL = "InChI=1S/C8H9NO2/c1-6(10)9-7-2-4-8(11)5-3-7/h2-5,11H,1H3,(H,9,10)"
ASPIRIN = "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)"
WATER = "InChI=1S/H2O/h1H2"


def test_featurize_shapes_and_alignment() -> None:
    features = featurize({"DB_A": CAFFEINE, "DB_B": PARACETAMOL, "DB_C": ASPIRIN})

    assert len(features) == 3
    assert features.failed == []
    # drug_ids are sorted, so callers can rely on a deterministic row order.
    assert features.drug_ids == ["DB_A", "DB_B", "DB_C"]
    assert features.descriptors.shape == (3, len(DESCRIPTOR_NAMES))
    assert features.morgan.shape == (3, MORGAN_BITS)
    assert features.maccs.shape == (3, MACCS_BITS)
    assert features.index_of("DB_B") == 1


def test_descriptors_are_finite_and_plausible() -> None:
    features = featurize({"caffeine": CAFFEINE})
    row = features.descriptors[0]

    assert np.isfinite(row).all()
    weight = row[DESCRIPTOR_NAMES.index("molecular_weight")]
    # Caffeine is C8H10N4O2, 194.19 g/mol.
    assert weight == pytest.approx(194.19, abs=0.05)
    assert row[DESCRIPTOR_NAMES.index("num_aromatic_rings")] == 2.0


def test_unparseable_inchi_is_reported_not_imputed() -> None:
    features = featurize({"good": ASPIRIN, "bad": "InChI=1S/not-a-molecule"})

    assert features.failed == ["bad"]
    assert features.drug_ids == ["good"]
    # The failure must not appear as a zero row, which would be
    # indistinguishable from a real measurement.
    assert features.descriptors.shape == (1, len(DESCRIPTOR_NAMES))


def test_fingerprints_are_binary() -> None:
    features = featurize({"a": CAFFEINE, "b": ASPIRIN})

    assert set(np.unique(features.morgan)).issubset({0, 1})
    assert set(np.unique(features.maccs)).issubset({0, 1})


def test_tanimoto_bounds_and_identity() -> None:
    features = featurize({"a": CAFFEINE, "b": PARACETAMOL})
    first, second = features.morgan[0], features.morgan[1]

    assert tanimoto(first, first) == 1.0
    assert 0.0 <= tanimoto(first, second) <= 1.0
    assert tanimoto(first, second) == tanimoto(second, first)


def test_tanimoto_of_disjoint_fingerprints_is_zero() -> None:
    left = np.array([1, 1, 0, 0], dtype=np.uint8)
    right = np.array([0, 0, 1, 1], dtype=np.uint8)

    assert tanimoto(left, right) == 0.0


def test_tanimoto_matrix_matches_pairwise() -> None:
    features = featurize({"a": CAFFEINE, "b": PARACETAMOL, "c": ASPIRIN, "d": WATER})
    matrix = tanimoto_matrix(features.morgan)

    assert matrix.shape == (4, 4)
    assert np.allclose(np.diag(matrix), 1.0)
    assert np.allclose(matrix, matrix.T)
    for i in range(4):
        for j in range(4):
            assert matrix[i, j] == pytest.approx(
                tanimoto(features.morgan[i], features.morgan[j]), abs=1e-6
            )


def test_tanimoto_matrix_handles_empty_fingerprint() -> None:
    # A molecule with no bits set must give 0 similarity, not a division by zero.
    bits = np.array([[0, 0, 0, 0], [1, 1, 0, 0]], dtype=np.uint8)
    matrix = tanimoto_matrix(bits)

    assert np.isfinite(matrix).all()
    assert matrix[0, 0] == 0.0
    assert matrix[0, 1] == 0.0


def test_featurize_of_nothing_is_empty_not_an_error() -> None:
    features = featurize({})

    assert len(features) == 0
    assert features.descriptors.shape == (0, len(DESCRIPTOR_NAMES))
