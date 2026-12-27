import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _DummyPlane:
    def __init__(self, array: np.ndarray):
        self.array = array


class _DummyMaskedImage:
    def __init__(self, image: np.ndarray, mask: np.ndarray, variance: np.ndarray):
        self._image = _DummyPlane(image)
        self._mask = _DummyPlane(mask)
        self._variance = _DummyPlane(variance)

    def getImage(self):
        return self._image

    def getMask(self):
        return self._mask

    def getVariance(self):
        return self._variance


class _UnpicklableExposure:
    """Simulates a C++-backed LSST Exposure whose MaskedImage arrays are readable."""

    def __init__(self, image: np.ndarray, mask: np.ndarray, variance: np.ndarray):
        self._masked_image = _DummyMaskedImage(image, mask, variance)

    def getMaskedImage(self):
        return self._masked_image

    def __reduce__(self):
        raise TypeError("cannot pickle C++ Exposure handle")


class _PicklableExposure:
    """Picklable Exposure-like object for ZLIB/LZMA cache tests."""

    def __init__(self, value: float):
        self.value = value


@pytest.fixture(autouse=True)
def mock_lsst_modules(monkeypatch):
    mock_modules = {
        "lsst": MagicMock(),
        "lsst.geom": MagicMock(),
        "lsst.skymap": MagicMock(),
        "lsst.daf": MagicMock(),
        "lsst.daf.butler": MagicMock(),
        "lsst.afw": MagicMock(),
        "lsst.afw.image": MagicMock(),
        "lsst.afw.table": MagicMock(),
    }
    for name, mod in mock_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_numpy_compression_roundtrip_preserves_dtypes_and_arrays_for_unpicklable_exposure():
    from ripple.data_access.cutout_optimizer import CompressionMethod, CutoutCompressor

    image = np.arange(12, dtype=np.float32).reshape(3, 4)
    mask = np.array([[0, 1, 2, 4], [8, 16, 32, 64], [128, 256, 512, 1024]], dtype=np.int32)
    variance = np.full((3, 4), 2.5, dtype=np.float64)
    exposure = _UnpicklableExposure(image, mask, variance)

    compressor = CutoutCompressor()
    compressed, metrics = compressor.compress_cutout(exposure, method=CompressionMethod.NUMPY)

    assert metrics.original_size == image.nbytes + mask.nbytes + variance.nbytes
    assert metrics.compressed_size == len(compressed)

    restored, decomp_time = compressor.decompress_cutout(compressed, method=CompressionMethod.NUMPY)
    assert restored is not None
    assert decomp_time >= 0.0

    restored_mi = restored.getMaskedImage()
    restored_image = restored_mi.getImage().array
    restored_mask = restored_mi.getMask().array
    restored_variance = restored_mi.getVariance().array

    assert restored_image.dtype == image.dtype
    assert restored_mask.dtype == mask.dtype
    assert restored_variance.dtype == variance.dtype
    assert np.array_equal(restored_image, image)
    assert np.array_equal(restored_mask, mask)
    assert np.array_equal(restored_variance, variance)


def test_numpy_decompression_supports_legacy_payload_without_separate_dtypes():
    import pickle
    import zlib
    from ripple.data_access.cutout_optimizer import CompressionMethod, CutoutCompressor

    image = np.ones((2, 3), dtype=np.float32)
    mask = np.full((2, 3), 7, dtype=np.uint16)
    variance = np.full((2, 3), 0.5, dtype=np.float32)

    legacy_payload = pickle.dumps(
        {
            "image": zlib.compress(image.tobytes()),
            "mask": zlib.compress(mask.tobytes()),
            "variance": zlib.compress(variance.tobytes()),
            "shape": image.shape,
            "dtype": str(image.dtype),
        }
    )

    compressor = CutoutCompressor()
    restored, _ = compressor.decompress_cutout(legacy_payload, method=CompressionMethod.NUMPY)

    assert restored is not None
    assert restored.getMaskedImage().getMask().array.dtype == np.uint16
    assert np.array_equal(restored.getMaskedImage().getImage().array, image)
    assert np.array_equal(restored.getMaskedImage().getMask().array, mask)
    assert np.array_equal(restored.getMaskedImage().getVariance().array, variance)


@pytest.mark.parametrize("compression_name", ["NONE", "ZLIB"])
def test_cutout_optimizer_reuses_prefetched_neighbors_from_cache(compression_name):
    from ripple.data_access.cache_manager import CacheManager
    from ripple.data_access.cutout_optimizer import (
        CompressionMethod,
        CutoutOptimizer,
        CutoutRequest,
    )

    compression = CompressionMethod[compression_name]
    cache = CacheManager(max_size=64)
    optimizer = CutoutOptimizer(
        cache_manager=cache,
        enable_compression=True,
        enable_prefetching=True,
        enable_adaptive_sizing=False,
    )

    fetch_calls = []

    def fetch_fn(ra, dec, size, filt):
        fetch_calls.append((round(ra, 6), round(dec, 6), size, filt))
        return _PicklableExposure(round(ra + dec, 4))

    primary = CutoutRequest(
        ra=10.0,
        dec=20.0,
        size=64,
        filters=["r"],
        prefetch_neighbors=True,
        compression=compression,
    )
    _, primary_metrics = optimizer.optimize_cutout_request(primary, fetch_fn)
    assert primary_metrics.cache_hit is False

    # First spatial offset generated by CutoutPrefetcher is (-0.01, 0).
    calls_before_neighbor = len(fetch_calls)
    neighbor = CutoutRequest(
        ra=9.99,
        dec=20.0,
        size=64,
        filters=["r"],
        prefetch_neighbors=False,
        compression=compression,
    )
    neighbor_cutout, neighbor_metrics = optimizer.optimize_cutout_request(neighbor, fetch_fn)

    assert neighbor_metrics.cache_hit is True
    assert len(fetch_calls) == calls_before_neighbor
    assert isinstance(neighbor_cutout, _PicklableExposure)
    assert neighbor_cutout.value == pytest.approx(29.99)


def test_cutout_optimizer_numpy_compression_with_prefetch_and_slices():
    from ripple.data_access.cache_manager import CacheManager
    from ripple.data_access.cutout_optimizer import (
        CompressionMethod,
        CutoutOptimizer,
        CutoutRequest,
    )

    cache = CacheManager(max_size=32)
    optimizer = CutoutOptimizer(
        cache_manager=cache,
        enable_compression=True,
        enable_prefetching=True,
        enable_adaptive_sizing=False,
    )

    full_img = np.arange(32, dtype=np.float32).reshape(4, 8)
    full_mask = np.arange(32, dtype=np.int32).reshape(4, 8)
    full_var = np.ones((4, 8), dtype=np.float64)

    def fetch_fn(ra, dec, size, filt):
        # Return non-contiguous views to verify contiguous serialization.
        return _UnpicklableExposure(full_img[:, ::2], full_mask[:, ::2], full_var[:, ::2])

    primary = CutoutRequest(
        ra=12.0,
        dec=-5.0,
        size=4,
        filters=["i"],
        prefetch_neighbors=True,
        compression=CompressionMethod.NUMPY,
    )
    _, primary_metrics = optimizer.optimize_cutout_request(primary, fetch_fn)
    assert primary_metrics.cache_hit is False

    neighbor = CutoutRequest(
        ra=11.99,
        dec=-5.0,
        size=4,
        filters=["i"],
        prefetch_neighbors=False,
        compression=CompressionMethod.NUMPY,
    )
    restored, neighbor_metrics = optimizer.optimize_cutout_request(neighbor, fetch_fn)
    assert neighbor_metrics.cache_hit is True
    assert restored is not None
    assert np.array_equal(restored.getMaskedImage().getImage().array, full_img[:, ::2])
    assert np.array_equal(restored.getMaskedImage().getMask().array, full_mask[:, ::2])
    assert restored.getMaskedImage().getMask().array.dtype == np.int32
    assert restored.getMaskedImage().getVariance().array.dtype == np.float64

