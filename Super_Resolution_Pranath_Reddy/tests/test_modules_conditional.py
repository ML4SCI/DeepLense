"""Regression tests for Super_Resolution_Pranath_Reddy/src/modules_conditional.py."""

import sys
from pathlib import Path

import pytest
import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import modules_conditional as mc


def test_unet_default_init_moved_to_cpu_forward_and_backward():
    """UNet() must run on CPU after .to('cpu') even though init defaults device='cuda'."""
    model = mc.UNet().to("cpu")
    x = torch.randn(2, 1, 64, 64, requires_grad=True)
    t = torch.tensor([1, 5])
    cond = torch.randn(2, 1, 64, 64)

    out = model(x, t, cond)

    assert out.shape == (2, 1, 64, 64)
    assert out.device.type == "cpu"
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_unet_pos_encoding_follows_tensor_device():
    """UNet.pos_encoding should create frequencies on t.device, not stale self.device."""
    model = mc.UNet(device="cuda").to("cpu")
    t = torch.tensor([[3.0], [7.0]], device="cpu", dtype=torch.float32)

    enc = model.pos_encoding(t, model.time_dim)

    assert enc.shape == (2, model.time_dim)
    assert enc.device == t.device
    assert torch.isfinite(enc).all()


@pytest.mark.parametrize("height,width", [(32, 32), (64, 96)])
def test_unet_supports_non_64_and_nonsquare_resolutions(height, width):
    """SelfAttention should adapt to dynamic spatial dimensions divisible by 8."""
    model = mc.UNet(device="cpu")
    x = torch.randn(1, 1, height, width)
    t = torch.tensor([2])
    cond = torch.randn(1, 1, height, width)

    out = model(x, t, cond)

    assert out.shape == (1, 1, height, width)
    assert torch.isfinite(out).all()


def test_diffusion_default_init_works_without_explicit_device():
    """Diffusion() default init should match available hardware without crashing on CPU."""
    diff = mc.Diffusion(noise_steps=4, img_size=32)
    expected_type = "cuda" if torch.cuda.is_available() else "cpu"
    assert torch.device(diff.device).type == expected_type
    assert diff.alpha.device.type == expected_type


def test_diffusion_sample_preserves_eval_and_train_mode():
    """Diffusion.sample must restore the caller's original model.training state."""
    diff = mc.Diffusion(noise_steps=3, img_size=64, device="cpu")
    cond = torch.zeros(1, 1, 64, 64)

    eval_model = mc.UNet(device="cpu")
    eval_model.eval()
    _ = diff.sample(eval_model, 1, cond)
    assert eval_model.training is False

    train_model = mc.UNet(device="cpu")
    train_model.train()
    _ = diff.sample(train_model, 1, cond)
    assert train_model.training is True


def test_diffusion_sample_normalizes_per_sample_independently():
    """Each sample's min-max scaling in Diffusion.sample must be independent of other batch items."""
    diff = mc.Diffusion(noise_steps=2, img_size=8, device="cpu")
    t_idx = torch.tensor([1])
    alpha = diff.alpha[t_idx][:, None, None, None]
    alpha_hat = diff.alpha_hat[t_idx][:, None, None, None]
    scale = torch.sqrt(1.0 - alpha_hat) / (1.0 - alpha)

    # Create two spatially varying patterns with distinct intensity ranges inside [-1, 1]
    ramp_small = torch.linspace(-0.2, 0.2, 64).reshape(1, 1, 8, 8)
    ramp_large = torch.linspace(-1.0, 1.0, 64).reshape(1, 1, 8, 8)

    class ExactTargetModel(torch.nn.Module):
        def forward(self, x, t, cond):
            # Choose predicted_noise so single DDPM step (i=1, noise=0) recovers `cond` exactly.
            return (x - cond * torch.sqrt(alpha)) * scale

    model = ExactTargetModel()
    single = diff.sample(model, 1, ramp_small)
    batched = diff.sample(model, 2, torch.cat([ramp_small, ramp_large], dim=0))

    assert torch.allclose(batched[0:1], single, atol=1e-6)
    assert torch.isclose(single.min(), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(single.max(), torch.tensor(1.0), atol=1e-6)


def test_diffusion_sample_constant_output_produces_no_nan():
    """Constant image output in Diffusion.sample must not divide by zero or produce NaN."""
    diff = mc.Diffusion(noise_steps=2, img_size=8, device="cpu")
    t_idx = torch.tensor([1])
    alpha = diff.alpha[t_idx][:, None, None, None]
    alpha_hat = diff.alpha_hat[t_idx][:, None, None, None]
    scale = torch.sqrt(1.0 - alpha_hat) / (1.0 - alpha)

    class ConstantModel(torch.nn.Module):
        def forward(self, x, t, cond):
            return (x - cond * torch.sqrt(alpha)) * scale

    const_cond = torch.full((2, 1, 8, 8), 2.0)
    out = diff.sample(ConstantModel(), 2, const_cond)

    assert out.shape == (2, 1, 8, 8)
    assert torch.isfinite(out).all(), f"Expected finite output for constant tensor, got {out}"


def test_diffusion_sample_rejects_invalid_inputs():
    """Diffusion.sample validates n, lat dimensionality, and batch compatibility."""
    diff = mc.Diffusion(noise_steps=2, img_size=8, device="cpu")

    class DummyDenoiser(torch.nn.Module):
        def forward(self, x, t, cond):
            return torch.zeros_like(x)

    model = DummyDenoiser()

    with pytest.raises(ValueError, match="n"):
        diff.sample(model, 0, torch.zeros(1, 1, 8, 8))
    with pytest.raises(ValueError, match="4D"):
        diff.sample(model, 1, torch.zeros(1, 8, 8))
    with pytest.raises(ValueError, match="Batch size"):
        diff.sample(model, 2, torch.zeros(3, 1, 8, 8))


def test_diffusion_noise_images_handles_device_transfer():
    """Diffusion.noise_images matches input tensor device cleanly."""
    diff = mc.Diffusion(noise_steps=4, img_size=16, device="cpu")
    x = torch.randn(2, 1, 16, 16)
    t = diff.sample_timesteps(2)
    noised, eps = diff.noise_images(x, t)
    assert noised.shape == x.shape and eps.shape == x.shape
    assert torch.isfinite(noised).all()

