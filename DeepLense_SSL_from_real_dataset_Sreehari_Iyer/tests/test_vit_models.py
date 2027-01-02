from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from selfsupervised.models.vit import Block, DropPath, VisionTransformer  # noqa: E402


@pytest.mark.parametrize("default_all,override,expected_ndim", [
    (False, None, 2),
    (False, True, 3),
    (True, None, 3),
    (True, False, 2),
])
def test_return_all_tokens_honored_per_call(default_all, override, expected_ndim):
    torch.manual_seed(0)
    vit = VisionTransformer(
        image_size=32,
        input_channels=1,
        patch_size=8,
        embed_dim=32,
        depth=1,
        num_heads=4,
        return_all_tokens=default_all,
    )
    vit.eval()
    x = torch.randn(2, 1, 32, 32)
    out = vit(x, return_all_tokens=override)
    assert out.ndim == expected_ndim
    if expected_ndim == 3:
        assert out.shape == (2, 17, 32)
    else:
        assert out.shape == (2, 32)

    all_tokens = vit(x, return_all_tokens=True)
    cls_token = vit(x, return_all_tokens=False)
    assert torch.allclose(all_tokens[:, 0], cls_token)


def test_nonsquare_image_and_asymmetric_patch_size():
    torch.manual_seed(0)
    vit = VisionTransformer(
        image_size=(32, 48),
        input_channels=1,
        patch_size=(8, 16),
        embed_dim=32,
        depth=1,
        num_heads=4,
        return_all_tokens=True,
    )
    vit.eval()

    x_native = torch.randn(2, 1, 32, 48)
    out_native = vit(x_native)
    assert out_native.shape == (2, 1 + 4 * 3, 32)

    x_resized = torch.randn(2, 1, 40, 64)
    out_resized = vit(x_resized)
    assert out_resized.shape == (2, 1 + 5 * 4, 32)


def test_interpolate_pos_encoding_preserves_height_width_orientation():
    vit = VisionTransformer(
        image_size=(32, 48),
        input_channels=1,
        patch_size=(8, 16),
        embed_dim=2,
        depth=1,
        num_heads=1,
    )
    # Encode row index in channel 0 and column index in channel 1 of pos_embed.
    base_h, base_w = 4, 3
    rows = torch.arange(base_h, dtype=torch.float32)[:, None].expand(base_h, base_w)
    cols = torch.arange(base_w, dtype=torch.float32)[None, :].expand(base_h, base_w)
    with torch.no_grad():
        vit.pos_embed.zero_()
        vit.pos_embed[0, 1:, 0] = rows.reshape(-1)
        vit.pos_embed[0, 1:, 1] = cols.reshape(-1)

    dummy_tokens = torch.zeros(1, 1 + 8 * 6, 2)
    interp = vit.interpolate_pos_encoding(dummy_tokens, w=96, h=64)
    patch_grid = interp[0, 1:].reshape(8, 6, 2)
    # Channel 0 (row coordinate) should stay constant across width columns, vary down rows.
    assert patch_grid[:, 0, 0].std() > 0.5
    assert patch_grid[0, :, 0].std() < 1e-4
    # Channel 1 (col coordinate) should stay constant down rows, vary across columns.
    assert patch_grid[0, :, 1].std() > 0.3
    assert patch_grid[:, 0, 1].std() < 1e-4


def test_channel_vit_nonsquare_forward():
    vit = VisionTransformer(
        image_size=(32, 48),
        input_channels=3,
        patch_size=(8, 16),
        patch_embedding_type="channel_vit",
        embed_dim=32,
        depth=1,
        num_heads=4,
        return_all_tokens=True,
    )
    vit.eval()
    assert vit(torch.randn(2, 3, 32, 48)).shape == (2, 1 + 3 * 4 * 3, 32)
    assert vit(torch.randn(2, 3, 40, 64)).shape == (2, 1 + 3 * 5 * 4, 32)


@pytest.mark.parametrize("norm_layer", [nn.LayerNorm, nn.BatchNorm1d])
def test_block_get_attn_supports_layernorm_and_batchnorm1d(norm_layer):
    torch.manual_seed(0)
    block = Block(dim=32, num_heads=4, norm_layer=norm_layer)
    block.eval()
    x = torch.randn(2, 17, 32)  # N=17 != dim=32 catches un-permuted BatchNorm1d

    y = block(x)
    attn = block.get_attn(x)
    assert y.shape == (2, 17, 32)
    assert attn.shape == (2, 4, 17, 17)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 4, 17), atol=1e-5)


def test_drop_path_and_masked_image_modeling():
    torch.manual_seed(0)
    dp = DropPath(0.5)
    dp.train()
    x_bf16 = torch.ones(8, 4, dtype=torch.bfloat16)
    out_bf16 = dp(x_bf16)
    assert out_bf16.dtype == torch.bfloat16
    assert out_bf16.device == x_bf16.device

    vit = VisionTransformer(
        image_size=32,
        input_channels=1,
        patch_size=8,
        embed_dim=32,
        depth=1,
        num_heads=4,
        return_all_tokens=True,
        masked_im_modeling=True,
    )
    mask = torch.zeros(2, 4, 4, dtype=torch.bool)
    mask[:, :2, :2] = True
    out = vit((torch.randn(2, 1, 32, 32), mask))
    assert out.shape == (2, 17, 32)


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError, match="Unsupported patch_embedding_type"):
        VisionTransformer(
            image_size=32,
            input_channels=1,
            patch_size=8,
            patch_embedding_type="unknown",
            embed_dim=32,
        )

    vit = VisionTransformer(image_size=32, input_channels=1, patch_size=8, embed_dim=32, depth=1, num_heads=4)
    with pytest.raises(ValueError, match="4D input tensor"):
        vit(torch.randn(2, 32, 32))
    with pytest.raises(ValueError, match="smaller than patch_size"):
        vit.interpolate_pos_encoding(torch.zeros(1, 1, 32), w=4, h=4)

    ch_vit = VisionTransformer(
        image_size=32,
        input_channels=3,
        patch_size=8,
        patch_embedding_type="channel_vit",
        embed_dim=32,
        depth=1,
        num_heads=4,
    )
    with pytest.raises(ValueError, match="channel count"):
        ch_vit.interpolate_pos_encoding(torch.zeros(1, 49, 32), w=32, h=32, c=None)
