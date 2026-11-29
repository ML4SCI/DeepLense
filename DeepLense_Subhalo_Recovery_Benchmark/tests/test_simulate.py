import numpy as np
import pytest

pytest.importorskip("lenstronomy")
pytest.importorskip("astropy")

from subhalo_benchmark import BenchmarkConfig, Bicubic, NativeLR, run_benchmark  # noqa: E402
from subhalo_benchmark.simulate import PairedLensSimulator, Subhalo, add_noise, einstein_radius_arcsec  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    return PairedLensSimulator()


def test_einstein_radius_matches_deeplense_convention():
    # Value from DeepLens.mass_to_radius(1e12, 0.5, 1.0) with H0=70, Om0=0.3.
    assert einstein_radius_arcsec(1e12) == pytest.approx(1.2815, rel=1e-3)


def test_einstein_radius_rejects_source_in_front_of_lens():
    with pytest.raises(ValueError):
        einstein_radius_arcsec(1e12, z_lens=1.0, z_source=0.5)


def test_resolutions_share_field_of_view(sim):
    smooth = sim.render(None)
    assert smooth.lr.shape == (64, 64)
    assert smooth.hr.shape == (128, 128)
    assert sim.lr_pixel_scale * 64 == pytest.approx(sim.hr_pixel_scale * 128)
    # Same total flux at both resolutions.
    assert smooth.hr.sum() == pytest.approx(smooth.lr.sum(), rel=0.02)


def test_subhalo_change_peaks_at_subhalo_and_falls_off(sim):
    smooth = sim.render(None)
    x, y = sim.main_theta_E, 0.0  # on the Einstein ring, where arcs are
    with_sub = sim.render(Subhalo(mass=1e10, x=x, y=y))
    diff = np.abs(with_sub.hr - smooth.hr)
    coords = (np.arange(128) - 63.5) * sim.hr_pixel_scale
    xx, yy = np.meshgrid(coords, coords)
    r = np.hypot(xx - x, yy - y)
    assert r.flat[diff.argmax()] < 0.3
    # A point mass deflects at long range (alpha = theta_E^2 / r), so distant
    # arcs move a little too, but much less than those next to the subhalo.
    assert diff[r > 1.0].max() < 0.25 * diff.max()
    assert diff[r > 2.0].max() < diff[r > 1.0].max()


def test_zero_mass_subhalo_equals_smooth(sim):
    smooth = sim.render(None)
    np.testing.assert_allclose(sim.render(Subhalo(mass=0.0, x=0.5, y=0.5)).lr, smooth.lr)


def test_noise_is_reproducible_and_unbiased(sim):
    image = sim.render(None).lr
    a = sim.add_noise(image, seed=1)
    np.testing.assert_array_equal(a, sim.add_noise(image, seed=1))
    assert not np.array_equal(a, sim.add_noise(image, seed=2))
    n, exposure, rms = 400, 1e3, 0.01
    stack = np.stack([add_noise(image, s, exposure_time=exposure, background_rms=rms) for s in range(n)])
    expected_sd = np.sqrt(np.clip(image, 0, None) / exposure + rms**2)
    np.testing.assert_allclose(stack.std(axis=0), expected_sd, rtol=0.15)
    z = (stack.mean(axis=0) - image) / (expected_sd / np.sqrt(n))
    assert np.abs(z).max() < 5


def test_quick_benchmark_runs_end_to_end(sim):
    config = BenchmarkConfig.quick()
    config.masses = [1e10]
    config.grid_points = 3
    result = run_benchmark([NativeLR(), Bicubic()], config, simulator=sim, progress=False)
    rates = result.detection_rate["native_lr"]["chi2"]
    assert rates.shape == (1, 3, 3)
    assert np.all((rates >= 0) & (rates <= 1))
    assert {row["method"] for row in result.summary()} == {"native_lr", "bicubic"}
