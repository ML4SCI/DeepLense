import os

import numpy as np
import pytest

from subhalo_benchmark.methods import PHYSICS_SR_DIR, Bicubic, HighResTruth, NativeLR, bicubic_upscale


def test_bicubic_shape_and_constant_preserved():
    images = np.full((3, 8, 8), 2.5)
    out = bicubic_upscale(images, 2)
    assert out.shape == (3, 16, 16)
    np.testing.assert_allclose(out, 2.5)


def test_bicubic_matches_pytorch():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    images = rng.normal(size=(4, 12, 12))
    expected = torch.nn.functional.interpolate(
        torch.tensor(images)[:, None], scale_factor=2, mode="bicubic", align_corners=False
    )[:, 0].numpy()
    np.testing.assert_allclose(bicubic_upscale(images, 2), expected, atol=1e-10)


def test_reference_methods_pass_through():
    lr, hr = np.ones((2, 4, 4)), np.zeros((2, 8, 8))
    assert NativeLR()(lr, hr).shape == (2, 4, 4)
    assert HighResTruth()(lr, hr).shape == (2, 8, 8)
    assert Bicubic()(lr, hr).shape == (2, 8, 8)


@pytest.mark.skipif(not os.path.exists(os.path.join(PHYSICS_SR_DIR, "fGAN", "Weights_2.pt")),
                    reason="fGAN weights not available")
def test_fgan_adapter_outputs_hr_images():
    pytest.importorskip("torch")
    from subhalo_benchmark.methods import PhysicsInformedFGAN

    rng = np.random.default_rng(0)
    lr = rng.uniform(0, 1, size=(3, 64, 64))
    out = PhysicsInformedFGAN(device="cpu")(lr, None)
    assert out.shape == (3, 128, 128)
    assert np.isfinite(out).all()
    # The re-lensed Sersic image is min-max normalised per image.
    np.testing.assert_allclose(out.max(axis=(1, 2)), 1.0, atol=1e-5)
