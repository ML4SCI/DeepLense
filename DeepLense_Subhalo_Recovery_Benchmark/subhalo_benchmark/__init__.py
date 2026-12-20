"""Subhalo injection-recovery benchmark for DeepLense super-resolution (ML4SCI/DeepLense#266)."""

from .detection import MatchedFPRDetector, NullModel, threshold_at_fpr
from .methods import AVAILABLE_METHODS, Bicubic, HighResTruth, Method, NativeLR, build_methods
from .sensitivity import BenchmarkConfig, SensitivityResult, run_benchmark
from .simulate import LensConfig, PairedLensSimulator, Subhalo, add_noise, einstein_radius_arcsec
