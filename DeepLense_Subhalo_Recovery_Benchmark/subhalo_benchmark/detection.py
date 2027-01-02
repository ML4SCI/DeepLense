"""
Detection at a matched false-positive rate.

Every method (native, bicubic, fGAN, ...) produces images with its own scale,
noise texture and artefacts, so a single fixed threshold would not be a fair
comparison. Instead, for each method:

1. A *null model* (per-pixel mean and variance) is fitted to that method's
   outputs on smooth-lens noise realisations.
2. A test statistic measures how far one output is from the null model.
3. The threshold is the (1 - FPR) quantile of that statistic on a separate,
   held-out set of smooth realisations, so every method makes false
   detections at the same rate.
4. Detection probability is the fraction of subhalo realisations above that
   threshold.

Two statistics are provided:

* ``chi2`` (blind): mean squared, variance-weighted deviation from the null
  mean. It needs no knowledge of the subhalo, so it measures whether *any*
  detectable change survives the method.
* ``matched`` (oracle): projection onto the expected subhalo signal, which is
  estimated from a separate set of subhalo realisations. It is the most
  powerful linear test for a known signal, so it gives an upper bound on what
  a detector could recover from that method's output.

The per-pixel variance ignores correlations between pixels. That only costs
statistical power; the false-positive rate stays exact because the threshold
is set empirically.
"""

from dataclasses import dataclass

import numpy as np

STATISTICS = ("chi2", "matched")


@dataclass
class NullModel:
    mean: np.ndarray
    var: np.ndarray

    @classmethod
    def fit(cls, null_images, var_floor_frac=1e-3):
        """
        :param null_images: Array of shape (n, H, W), method outputs on smooth lenses
        :param var_floor_frac: Pixels whose variance is below this fraction of the
            median non-zero variance are floored to it. Without a floor, a pixel that
            is constant on smooth images (e.g. clipped to 0) would make any change
            there look infinitely significant.
        """
        null_images = _as_stack(null_images)
        if null_images.shape[0] < 2:
            raise ValueError("Need at least two smooth realisations to fit the null model.")
        mean = null_images.mean(axis=0)
        var = null_images.var(axis=0, ddof=1)
        positive = var[var > 0]
        floor = var_floor_frac * (np.median(positive) if positive.size else 1.0)
        return cls(mean=mean, var=np.maximum(var, floor))


def chi2_statistic(images, null):
    images = _as_stack(images)
    return np.mean((images - null.mean) ** 2 / null.var, axis=(1, 2))


def matched_template(signal_images, null):
    """Expected subhalo signal in a method's output, whitened by the null variance."""
    signal_images = _as_stack(signal_images)
    template = (signal_images.mean(axis=0) - null.mean) / null.var
    norm = np.sqrt(np.sum(template**2 * null.var))
    if norm == 0:
        return np.zeros_like(template)
    return template / norm


def matched_statistic(images, null, template):
    images = _as_stack(images)
    return np.sum((images - null.mean) * template, axis=(1, 2))


def threshold_at_fpr(null_statistics, fpr):
    """
    Threshold whose *expected* false-positive rate on new smooth images is at
    most ``fpr`` (detections are ``statistic > threshold``).

    If k of the n calibration statistics lie above the threshold, a new
    exchangeable null statistic exceeds it with probability (k + 1) / (n + 1).
    Simply allowing k = n * fpr would therefore overshoot the target slightly;
    this picks the largest k with (k + 1) / (n + 1) <= fpr instead.
    """
    null_statistics = np.sort(np.asarray(null_statistics, dtype=float))
    n = null_statistics.size
    if not 0 < fpr < 1:
        raise ValueError("fpr must be between 0 and 1.")
    k = int(np.floor(fpr * (n + 1))) - 1  # calibration images allowed above threshold
    if k < 0:
        raise ValueError(
            f"{n} calibration images cannot resolve a false-positive rate of {fpr}; "
            f"use at least {int(np.ceil(1 / fpr)) - 1}."
        )
    return null_statistics[n - k - 1]


def wilson_interval(successes, trials, z=1.96):
    """95% Wilson score interval for a binomial proportion."""
    if trials == 0:
        return (np.nan, np.nan)
    p = successes / trials
    denom = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class DetectionResult:
    statistic: str
    threshold: float
    detection_rate: float
    detection_ci: tuple
    n_signal: int
    # Empirical FPR on smooth images not used for fitting or calibration.
    test_fpr: float
    n_null_test: int


class MatchedFPRDetector:
    """
    Calibrated detector for one method.

    :param null_fit: Smooth-lens outputs used to fit the null model
    :param null_calibration: Smooth-lens outputs used only to set thresholds
    :param null_test: Smooth-lens outputs used only to check the achieved FPR
    :param fpr: Target false-positive rate
    """

    def __init__(self, null_fit, null_calibration, null_test, fpr=0.05, var_floor_frac=1e-3):
        self.fpr = fpr
        self.null = NullModel.fit(null_fit, var_floor_frac=var_floor_frac)
        self._null_cal = _as_stack(null_calibration)
        self._null_test = _as_stack(null_test)
        self._chi2_threshold = threshold_at_fpr(chi2_statistic(self._null_cal, self.null), fpr)
        self._chi2_test = chi2_statistic(self._null_test, self.null)

    def evaluate(self, signal_test, statistic="chi2", signal_template=None):
        """
        :param signal_test: Subhalo outputs to measure the detection rate on
        :param statistic: ``"chi2"`` or ``"matched"``
        :param signal_template: For ``matched`` only: subhalo outputs, disjoint from
            ``signal_test``, used to estimate the expected signal
        :return: ``DetectionResult``
        """
        signal_test = _as_stack(signal_test)
        if statistic == "chi2":
            threshold = self._chi2_threshold
            scores = chi2_statistic(signal_test, self.null)
            null_test_scores = self._chi2_test
        elif statistic == "matched":
            if signal_template is None:
                raise ValueError("The matched statistic needs signal_template images.")
            template = matched_template(signal_template, self.null)
            threshold = threshold_at_fpr(matched_statistic(self._null_cal, self.null, template), self.fpr)
            scores = matched_statistic(signal_test, self.null, template)
            null_test_scores = matched_statistic(self._null_test, self.null, template)
        else:
            raise ValueError(f"Unknown statistic {statistic!r}; choose from {STATISTICS}.")

        hits = int(np.sum(scores > threshold))
        return DetectionResult(
            statistic=statistic,
            threshold=float(threshold),
            detection_rate=hits / len(scores),
            detection_ci=wilson_interval(hits, len(scores)),
            n_signal=len(scores),
            test_fpr=float(np.mean(null_test_scores > threshold)),
            n_null_test=len(null_test_scores),
        )


def _as_stack(images):
    images = np.asarray(images, dtype=float)
    if images.ndim == 2:
        images = images[None]
    if images.ndim != 3:
        raise ValueError(f"Expected images of shape (n, H, W), got {images.shape}.")
    return images
