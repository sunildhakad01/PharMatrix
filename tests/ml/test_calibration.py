"""Calibration tests.

Two properties carry the weight here: the Brier decomposition must actually
decompose the Brier score, and temperature scaling must not reorder anything.
If the second failed, calibrating would silently change which pairs the
interface ranks highest while every ranking metric kept saying it had not.
"""

from __future__ import annotations

import numpy as np
import pytest

from pharmatrix.evaluation.calibration import (
    TemperatureScaler,
    adjust_base_rate,
    calibration_report,
    fit_temperature,
    reliability_bins,
)

RNG = np.random.default_rng(0)


def _well_calibrated(size: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Scores whose values are, by construction, the true probabilities."""
    scores = RNG.uniform(0.02, 0.98, size=size)
    truth = (RNG.uniform(size=size) < scores).astype(int)
    return truth, scores


# --- reliability bins -------------------------------------------------------


def test_perfect_calibration_has_near_zero_error() -> None:
    truth, scores = _well_calibrated()

    report = calibration_report(truth, scores)

    assert report.expected_calibration_error < 0.03
    assert report.reliability < 0.005


def test_overconfidence_shows_a_positive_gap() -> None:
    """Scores pushed toward the extremes must read as overconfident."""
    truth, scores = _well_calibrated()
    overconfident = np.clip(scores * 1.6 - 0.3, 0.001, 0.999)

    report = calibration_report(truth, overconfident)
    high = [b for b in report.bins if b.lower >= 0.8]

    assert report.expected_calibration_error > 0.05
    assert all(b.gap > 0 for b in high), "high-confidence bins should overshoot"


def test_empty_bins_are_omitted_not_counted_as_perfect() -> None:
    truth = np.array([0, 1, 0, 1])
    scores = np.array([0.45, 0.46, 0.47, 0.48])

    bins = reliability_bins(truth, scores, bins=10)

    assert len(bins) == 1
    assert bins[0].count == 4


def test_a_score_of_exactly_one_lands_in_the_last_bin() -> None:
    bins = reliability_bins(np.array([1, 1]), np.array([1.0, 1.0]), bins=10)

    assert len(bins) == 1
    assert bins[0].upper == pytest.approx(1.0)
    assert bins[0].count == 2


def test_bin_counts_sum_to_the_sample_size() -> None:
    truth, scores = _well_calibrated(500)

    bins = reliability_bins(truth, scores)

    assert sum(b.count for b in bins) == 500


# --- Brier decomposition ----------------------------------------------------


def test_brier_decomposition_reconstructs_the_brier_score() -> None:
    """Brier = reliability - resolution + uncertainty, within binning error."""
    truth, scores = _well_calibrated(3000)

    report = calibration_report(truth, scores, bins=20)
    reconstructed = report.reliability - report.resolution + report.uncertainty

    assert reconstructed == pytest.approx(report.brier_score, abs=0.01)


def test_uncertainty_depends_only_on_the_labels() -> None:
    truth = np.array([1] * 300 + [0] * 700)
    first = calibration_report(truth, RNG.uniform(size=1000))
    second = calibration_report(truth, RNG.uniform(size=1000))

    assert first.uncertainty == pytest.approx(second.uncertainty)
    assert first.uncertainty == pytest.approx(0.3 * 0.7)


def test_calibration_needs_observations() -> None:
    with pytest.raises(ValueError, match="at least one observation"):
        calibration_report(np.array([]), np.array([]))


# --- temperature scaling ----------------------------------------------------


def test_temperature_scaling_never_changes_the_ranking() -> None:
    """The reason to prefer temperature scaling: AUROC cannot move."""
    scores = RNG.uniform(0.01, 0.99, size=500)

    for temperature in (0.3, 1.0, 2.5, 9.0):
        scaled = TemperatureScaler(temperature)(scores)
        assert np.array_equal(np.argsort(scores), np.argsort(scaled))


def test_a_temperature_of_one_is_the_identity() -> None:
    scores = RNG.uniform(0.01, 0.99, size=200)

    assert np.allclose(TemperatureScaler(1.0)(scores), scores, atol=1e-6)


def test_fitting_corrects_an_overconfident_model() -> None:
    truth, scores = _well_calibrated(4000)
    logits = np.log(scores / (1 - scores))
    overconfident = 1.0 / (1.0 + np.exp(-logits * 3.0))

    scaler = fit_temperature(truth, overconfident)
    corrected = scaler(overconfident)

    # Recovering a temperature near 3 undoes the inflation.
    assert scaler.temperature > 1.5
    before = calibration_report(truth, overconfident).expected_calibration_error
    after = calibration_report(truth, corrected).expected_calibration_error
    assert after < before


def test_fitting_leaves_a_calibrated_model_roughly_alone() -> None:
    truth, scores = _well_calibrated(4000)

    scaler = fit_temperature(truth, scores)

    assert 0.7 < scaler.temperature < 1.4


def test_fitting_needs_observations() -> None:
    with pytest.raises(ValueError, match="at least one observation"):
        fit_temperature(np.array([]), np.array([]))


# --- base rate adjustment ---------------------------------------------------


def test_adjusting_to_the_same_rate_changes_nothing() -> None:
    scores = RNG.uniform(0.01, 0.99, size=100)

    adjusted = adjust_base_rate(scores, fitted_rate=0.5, target_rate=0.5)

    assert np.allclose(adjusted, scores, atol=1e-6)


def test_adjusting_to_a_rarer_outcome_lowers_every_score() -> None:
    """The headline consequence: 1:1 evaluation inflates every probability."""
    scores = RNG.uniform(0.01, 0.99, size=100)

    adjusted = adjust_base_rate(scores, fitted_rate=0.5, target_rate=0.049)

    assert np.all(adjusted < scores)


def test_base_rate_adjustment_preserves_ranking() -> None:
    scores = RNG.uniform(0.01, 0.99, size=200)

    adjusted = adjust_base_rate(scores, fitted_rate=0.5, target_rate=0.049)

    assert np.array_equal(np.argsort(scores), np.argsort(adjusted))


@pytest.mark.parametrize(
    ("fitted", "target"), [(0.0, 0.5), (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (-0.1, 0.5)]
)
def test_impossible_rates_are_rejected(fitted: float, target: float) -> None:
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        adjust_base_rate(np.array([0.5]), fitted_rate=fitted, target_rate=target)
