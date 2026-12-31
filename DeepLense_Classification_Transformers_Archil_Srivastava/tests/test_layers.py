import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers import PatchEncoder, Patches, Transformer


def test_transformer_batch_elements_are_independent_with_no_cross_sample_leakage():
    """Samples in a mini-batch must not attend to or leak gradients into other samples."""
    torch.manual_seed(0)
    block = Transformer(
        num_patches=16,
        transformer_units=[64, 32],
        num_heads=4,
        projection_dim=32,
        dropout_rate=0.0,
    )
    block.eval()

    x = torch.randn(3, 16, 32, requires_grad=True)
    out_batch = block(x)
    assert out_batch.shape == (3, 16, 32)

    # Output for sample 0 must match single-item inference identically.
    with torch.no_grad():
        out_single = block(x[:1].detach())
    assert torch.allclose(out_batch[:1], out_single, atol=1e-6, rtol=1e-5)

    # Perturbing sample 1 must produce strictly zero gradient w.r.t. sample 0 output.
    grad_x = torch.autograd.grad(out_batch[0].sum(), x, retain_graph=False)[0]
    assert torch.allclose(grad_x[1:], torch.zeros_like(grad_x[1:]))
    assert grad_x[0].abs().sum() > 0
    assert block.attention.batch_first is True


def test_transformer_attends_across_spatial_patches_even_at_batch_size_one():
    """Attention weights must have shape (batch_size, num_patches, num_patches)."""
    torch.manual_seed(1)
    block = Transformer(
        num_patches=9,
        transformer_units=[64, 32],
        num_heads=4,
        projection_dim=32,
        dropout_rate=0.0,
    )
    block.eval()

    x = torch.randn(2, 9, 32)
    with torch.no_grad():
        _, attn_weights = block.attention(x, x, x, need_weights=True)
    assert attn_weights.shape == (2, 9, 9)


def test_patches_and_patch_encoder_end_to_end_pipeline():
    """Verify full Patches -> PatchEncoder -> Transformer forward pass preserves shape & gradients."""
    torch.manual_seed(2)
    patches_layer = Patches(patch_size=16)
    img = torch.randn(2, 1, 62, 62)  # F.pad(..., (1,1,1,1)) -> 64x64 -> 4x4=16 patches
    patches = patches_layer(img)
    assert patches.shape == (2, 16, 256)

    encoder = PatchEncoder(num_patches=16, patch_dim=256, projection_dim=32)
    block = Transformer(
        num_patches=16,
        transformer_units=[64, 32],
        num_heads=4,
        projection_dim=32,
        dropout_rate=0.0,
    )

    encoded = encoder(patches)
    assert encoded.shape == (2, 16, 32)
    out = block(encoded)
    assert out.shape == (2, 16, 32)
    out.sum().backward()
    assert encoder.projection.weight.grad is not None
    assert encoder.position_embedding.weight.grad is not None


def test_layers_invalid_input_validation():
    with pytest.raises(ValueError, match="patch_size"):
        Patches(patch_size=0)

    patches_layer = Patches(patch_size=8)
    with pytest.raises(ValueError, match="4D"):
        patches_layer(torch.randn(16, 16))

    encoder = PatchEncoder(num_patches=16, patch_dim=64, projection_dim=32)
    with pytest.raises(ValueError, match="num_patches"):
        encoder(torch.randn(2, 8, 64))
