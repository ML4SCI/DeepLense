"""Regression tests for Physics_Informed_Transformers_For_Dark-Matter_Morphology_Lucas_Jose/models."""

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def test_transformer_lsa_block_instantiation_and_forward():
    """TransformerLSABlock imports MultiLocallySelfAttention and computes finite outputs."""
    from models import TransformerLSABlock

    block = TransformerLSABlock(
        embed_dim=32,
        num_heads=4,
        num_patches=4,
        num_hidden_neurons=64,
        activation_function=nn.ELU,
        device=torch.device("cpu"),
    )
    tokens = torch.randn(2, 5, 32)
    out = block(tokens)

    assert out.shape == (2, 5, 32)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("batch_size", [1, 2])
def test_lensiformer_end_to_end_forward_and_probabilities(batch_size):
    """Lensiformer instantiates and runs end-to-end classification on 64x64 images."""
    from models import Lensiformer

    model = Lensiformer(
        image_size=64,
        patch_size=32,
        embed_dim=64,
        in_channels=1,
        num_classes=2,
        num_heads=4,
        num_hidden_neurons=32,
        num_hidden_layers=2,
        transformer_activation=nn.ELU,
        feedforward_activation=nn.ELU,
        num_transformer_blocks=1,
        device=torch.device("cpu"),
    )
    images = torch.rand(batch_size, 1, 64, 64)
    probs = model(images)

    assert probs.shape == (batch_size, 2)
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(dim=1), torch.ones(batch_size), atol=1e-5)


def test_package_relative_imports_work_from_repo_root(monkeypatch):
    """Package imports work when imported via the full project directory name."""
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    # Remove cached top-level `models` resolution only for the qualified import check
    import importlib

    pkg = importlib.import_module(
        "Physics_Informed_Transformers_For_Dark-Matter_Morphology_Lucas_Jose.models"
    )
    assert hasattr(pkg, "Lensiformer")
    assert hasattr(pkg, "TransformerLSABlock")
    assert hasattr(pkg, "RelativisticPhysicalInformedEncoder")


def test_rpi_encoder_handles_out_of_bounds_rays_without_crash():
    """Large deflection angles near the center must not trigger out-of-bounds gather/scatter crashes."""
    from models import RelativisticPhysicalInformedEncoder

    encoder = RelativisticPhysicalInformedEncoder(
        image_size=16,
        patch_size=8,
        embed_dim=32,
        num_patches=4,
        num_heads=4,
        num_hidden_neurons=32,
        transformer_activation_function=nn.ELU,
        num_transformer_blocks=1,
        device=torch.device("cpu"),
        k_min=0.8,
        k_max=1.5,
    )
    images = torch.rand(2, 1, 16, 16)
    patches = torch.rand(2, 5, 32)

    out = encoder(images, patches)

    assert out.shape == (2, 16, 16)
    assert torch.isfinite(out).all()
    assert (out >= 0.0).all() and (out <= 1.0).all()


def test_rpi_encoder_out_of_bounds_rays_do_not_wrap_or_overwrite_origin():
    """Out-of-bounds deflected rays must be discarded rather than wrapping across rows."""
    from models import RelativisticPhysicalInformedEncoder

    encoder = RelativisticPhysicalInformedEncoder(
        image_size=8,
        patch_size=4,
        embed_dim=16,
        num_patches=4,
        num_heads=4,
        num_hidden_neurons=16,
        transformer_activation_function=nn.ELU,
        num_transformer_blocks=1,
        device=torch.device("cpu"),
        pixel_scale=1.0,
        k_min=5.0,
        k_max=5.0,
    )
    # Pixel (4, 3) has x=0, y=-1, r=1 -> shifted_x=0 (idx=4), shifted_y=4 (idx=8 >= 8).
    # Without bounds filtering, idx 4*8 + 8 = 40 silently wraps to pixel (5, 0).
    images = torch.zeros(1, 1, 8, 8)
    images[0, 0, 4, 3] = 1.0
    patches = torch.zeros(1, 5, 16)

    out = encoder(images, patches)

    assert out.shape == (1, 8, 8)
    assert torch.isfinite(out).all()
    assert out[0, 5, 0].item() == 0.0
    assert torch.allclose(out, torch.zeros_like(out))


def test_rpi_encoder_zero_deflection_preserves_nonzero_pixels():
    """When k=0 (no deflection), non-zero grid pixels map back to their exact coordinates."""
    from models import RelativisticPhysicalInformedEncoder

    encoder = RelativisticPhysicalInformedEncoder(
        image_size=8,
        patch_size=4,
        embed_dim=16,
        num_patches=4,
        num_heads=4,
        num_hidden_neurons=16,
        transformer_activation_function=nn.ELU,
        num_transformer_blocks=1,
        device=torch.device("cpu"),
        k_min=0.0,
        k_max=0.0,
    )
    images = torch.zeros(1, 1, 8, 8)
    images[0, 0, 1, 2] = 1.0
    patches = torch.zeros(1, 5, 16)

    out = encoder(images, patches)

    assert out.shape == (1, 8, 8)
    assert torch.isclose(out[0, 1, 2], torch.tensor(1.0), atol=1e-5)
    # Zero everywhere except pixel (1, 2)
    mask = torch.ones(8, 8, dtype=torch.bool)
    mask[1, 2] = False
    assert torch.allclose(out[0][mask], torch.zeros(mask.sum()))


def test_modules_follow_runtime_tensor_device_when_self_device_is_stale():
    """Submodules use input tensor device & buffers rather than stale self.device attributes."""
    from models import (
        Lensiformer,
        MultiLocallySelfAttention,
        RelativisticPhysicalInformedEncoder,
        ShiftedPatchTokenization,
        TransformerLSABlock,
    )

    cpu = torch.device("cpu")
    stale_cuda = torch.device("cuda:0")

    mlsa = MultiLocallySelfAttention(embed_dim=16, num_heads=4, num_patches=4, device=cpu)
    mlsa.device = stale_cuda
    assert "attn_mask" in dict(mlsa.named_buffers())
    assert "attn_mask" not in mlsa.state_dict()  # non-persistent buffer keeps checkpoints compatible
    qkv = torch.randn(2, 5, 16)
    assert mlsa(qkv, qkv, qkv).device == cpu

    block = TransformerLSABlock(
        embed_dim=16, num_heads=4, num_patches=4, num_hidden_neurons=32,
        activation_function=nn.ELU, device=cpu,
    )
    block.device = stale_cuda
    block.mlsa.device = stale_cuda
    assert block(qkv).device == cpu

    spt = ShiftedPatchTokenization(image_size=16, patch_size=8, embed_dim=16, in_channels=1, device=cpu)
    spt.device = stale_cuda
    assert spt(torch.rand(2, 1, 16, 16)).device == cpu

    enc = RelativisticPhysicalInformedEncoder(
        image_size=16, patch_size=8, embed_dim=16, num_patches=4, num_heads=4,
        num_hidden_neurons=32, transformer_activation_function=nn.ELU,
        num_transformer_blocks=1, device=cpu,
    )
    enc.device = stale_cuda
    assert "flat_grid_x" in dict(enc.named_buffers())
    assert "flat_grid_x" not in enc.state_dict()
    assert enc(torch.rand(2, 1, 16, 16), torch.rand(2, 5, 16)).device == cpu

    lens = Lensiformer(
        image_size=16, patch_size=8, embed_dim=16, in_channels=1, num_classes=2,
        num_heads=4, num_hidden_neurons=32, num_hidden_layers=1,
        transformer_activation=nn.ELU, feedforward_activation=nn.ELU,
        num_transformer_blocks=1, device=cpu,
    )
    lens.device = stale_cuda
    lens.initial_tokenizer.device = stale_cuda
    lens.secondary_tokenizer.device = stale_cuda
    lens.encoder.device = stale_cuda
    assert lens(torch.rand(2, 1, 16, 16)).device == cpu


def test_spt_rejects_non_divisible_patch_size():
    """ShiftedPatchTokenization raises ValueError when image size is not divisible by patch size."""
    from models import ShiftedPatchTokenization

    with pytest.raises(ValueError, match="divisible"):
        ShiftedPatchTokenization(
            image_size=64, patch_size=15, embed_dim=32, in_channels=1, device=torch.device("cpu")
        )
