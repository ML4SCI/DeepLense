"""Sanity tests. Run from the project folder:  python -m pytest -q tests"""
import numpy as np
import pytest

from subhalo_bench.benchmark import BenchConfig, min_detectable_mass, run_benchmark
from subhalo_bench.methods import Bicubic, CallableSR, HROracle, Native
from subhalo_bench.simulate import LensScene, SceneConfig


@pytest.fixture(scope="module")
def scene():
    return LensScene(SceneConfig(n_hr=64, pix_hr=0.08, factor=2))


def test_noise_is_one_exposure(scene):
    rng = np.random.default_rng(1)
    lr, hr = scene.observe(scene.hr_smooth, 4000, rng)
    assert np.allclose(scene.downsample(hr), lr)
    assert abs((lr - scene.lr_smooth).std() / scene.sigma_lr - 1) < 0.01


def test_subhalo_changes_image_and_scales_with_mass(scene):
    d = [np.abs(scene.render_hr((m, 1.0, 0.5)) - scene.hr_smooth).sum() for m in (1e8, 1e9, 1e10)]
    assert 0 < d[0] < d[1] < d[2]


def test_pixel_coordinates_match_lenstronomy(scene):
    x, y = scene._img_smooth.Data.pixel_coordinates
    assert np.allclose(x, scene.x_hr) and np.allclose(y, scene.y_hr)


def test_fpr_calibrated_and_tpr_monotone(scene):
    cfg = BenchConfig(masses=(1e8, 1e10), grid_n=3, grid_half=1.2, n_signal=32,
                      n_null_ref=256, n_null_thr=800, fpr=0.05, seed=3)
    res = run_benchmark(scene, [Native(), Bicubic(2), HROracle()], cfg, progress=lambda *_: None)
    se = np.sqrt(0.05 * 0.95 / 800)
    for name, d in res["methods"].items():
        for stat, f in d["fpr_check"].items():
            assert abs(f - 0.05) < 4 * se, (name, stat, f)
        for stat in ("chi2", "matched"):
            t = d["tpr"][stat].mean(axis=(1, 2))
            assert t[1] > t[0] and t[1] > 0.5, (name, stat, t)


def test_hallucinating_method_gains_nothing_at_fixed_fpr(scene):
    """A 'method' that paints random structure must not look more sensitive than bicubic:
    its hallucinations land in the null distribution and raise the threshold."""
    rng = np.random.default_rng(7)
    bic = Bicubic(2)

    def hallucinate(lr):
        out = bic(lr)
        return out + rng.normal(0, 0.5 * lr.std(), size=out.shape)

    cfg = BenchConfig(masses=(3e9,), grid_n=3, grid_half=1.2, n_signal=48,
                      n_null_ref=256, n_null_thr=600, seed=5)
    res = run_benchmark(scene, [bic, CallableSR(hallucinate, "hallucinate")], cfg, progress=lambda *_: None)
    b = res["methods"]["bicubic"]["tpr"]["matched"].mean()
    h = res["methods"]["hallucinate"]["tpr"]["matched"].mean()
    assert h <= b + 0.05


def test_min_detectable_mass():
    t = np.zeros((3, 1, 2))
    t[:, 0, 0] = [0.1, 0.6, 0.9]
    t[:, 0, 1] = [0.0, 0.2, 0.3]
    out = min_detectable_mass(t, np.array([1e8, 1e9, 1e10]))
    assert out[0, 0] == 1e9 and np.isnan(out[0, 1])
