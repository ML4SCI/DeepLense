import numpy as np
import pytest

from subhalo_benchmark.detection import (
    MatchedFPRDetector, NullModel, chi2_statistic, threshold_at_fpr, wilson_interval,
)

SHAPE = (16, 16)


def _null(n, seed):
    rng = np.random.default_rng(seed)
    base = np.linspace(0, 1, SHAPE[0] * SHAPE[1]).reshape(SHAPE)
    return base + rng.normal(0, 0.1, size=(n, *SHAPE))


def _bump(amplitude):
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    return amplitude * np.exp(-((xx - 8) ** 2 + (yy - 5) ** 2) / 4.0)


def _detector(fpr=0.05):
    return MatchedFPRDetector(_null(300, 1), _null(2000, 2), _null(2000, 3), fpr=fpr)


def test_threshold_keeps_expected_fpr_at_or_below_target():
    stats = np.arange(999, dtype=float)
    threshold = threshold_at_fpr(stats, 0.05)
    k = np.sum(stats > threshold)
    assert k == 49  # (49 + 1) / (999 + 1) == 0.05 exactly
    assert (k + 1) / (len(stats) + 1) <= 0.05


def test_threshold_rejects_too_few_calibration_images():
    with pytest.raises(ValueError, match="at least 99"):
        threshold_at_fpr(np.arange(50.0), 0.01)


@pytest.mark.parametrize("statistic", ["chi2", "matched"])
def test_held_out_fpr_matches_target(statistic):
    detector = _detector(fpr=0.05)
    signal = _null(200, 4) + _bump(0.05)
    result = detector.evaluate(signal[100:], statistic, signal_template=signal[:100])
    # 2000 held-out smooth images: binomial sd of the FPR is about 0.005.
    assert abs(result.test_fpr - 0.05) < 0.02


def test_no_signal_is_detected_at_the_false_positive_rate():
    detector = _detector()
    result = detector.evaluate(_null(1000, 5), "chi2")
    assert abs(result.detection_rate - 0.05) < 0.03


@pytest.mark.parametrize("statistic", ["chi2", "matched"])
def test_detection_rate_increases_with_signal(statistic):
    detector = _detector()
    rates = []
    for amplitude in (0.0, 0.1, 0.3, 1.0):
        signal = _null(300, 6) + _bump(amplitude)
        rates.append(detector.evaluate(signal[100:], statistic, signal_template=signal[:100]).detection_rate)
    assert rates == sorted(rates)
    assert rates[-1] > 0.95


def test_matched_filter_beats_blind_test_on_weak_signal():
    detector = _detector()
    signal = _null(300, 7) + _bump(0.1)
    blind = detector.evaluate(signal[100:], "chi2").detection_rate
    matched = detector.evaluate(signal[100:], "matched", signal_template=signal[:100]).detection_rate
    assert matched > blind


def test_matched_requires_template():
    with pytest.raises(ValueError, match="signal_template"):
        _detector().evaluate(_null(10, 8), "matched")


def test_variance_floor_keeps_constant_pixels_finite():
    null = _null(100, 9)
    null[:, 0, 0] = 0.0  # e.g. a pixel a method always clips to zero
    model = NullModel.fit(null)
    assert model.var[0, 0] > 0
    assert np.isfinite(chi2_statistic(null, model)).all()


def test_wilson_interval_contains_estimate():
    lo, hi = wilson_interval(30, 100)
    assert lo < 0.3 < hi
    assert wilson_interval(0, 50)[0] == 0.0
