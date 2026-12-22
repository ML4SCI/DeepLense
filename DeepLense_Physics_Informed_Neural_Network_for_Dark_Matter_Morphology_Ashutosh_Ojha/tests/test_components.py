import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPONENTS_DIR = PROJECT_ROOT / "components"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_components_import_and_instantiate_cleanly():
    from components import (
        ChangedPhysicsInformedEncoder,
        Decoder,
        FeedForwardBlock,
        Flatten,
        Lensiformer,
        MultiLocallySelfAttention,
        Physics,
        PhysicsInformedEncoder,
        ShiftPatchTokenizer,
        TransformerLSABlock,
    )

    block = TransformerLSABlock(
        embedding_dim=16,
        num_head=2,
        num_patches=16,
        num_hidden_neurons=16,
        num_hidden_layers=1,
        activation_function=nn.ELU,
        device=torch.device("cpu"),
    )
    assert isinstance(block, nn.Module)
    assert isinstance(Physics(), Physics)
    assert Flatten(16).num_neurons_flatten == 16
    assert callable(Lensiformer)
    assert callable(Decoder)
    assert callable(ChangedPhysicsInformedEncoder)
    assert callable(PhysicsInformedEncoder)
    assert callable(ShiftPatchTokenizer)
    assert callable(MultiLocallySelfAttention)
    assert callable(FeedForwardBlock)

    # Also verify direct script-style imports when components/ is on sys.path
    if str(COMPONENTS_DIR) not in sys.path:
        sys.path.insert(0, str(COMPONENTS_DIR))
    import Decoder as DecoderMod
    import Lensiformer as LensiformerMod

    assert hasattr(DecoderMod, "Decoder")
    assert hasattr(LensiformerMod, "Lensiformer")


@pytest.mark.parametrize("image_size,patch_size", [(32, 8), (64, 16)])
def test_lensiformer_supports_arbitrary_image_size_and_backward(image_size, patch_size):
    from components.Lensiformer import Lensiformer

    model = Lensiformer(
        image_size=image_size,
        patch_size=patch_size,
        embed_dim=16,
        in_channels=1,
        num_classes=3,
        num_heads=2,
        num_hidden_neurons=16,
        num_hidden_layers=1,
        transformer_activation=nn.ELU,
        feedforward_activation=nn.ELU,
        num_transformer_blocks=1,
        device=torch.device("cpu"),
    )
    images = torch.randn(2, 1, image_size, image_size)
    distortions = torch.randn(2, 1, image_size, image_size)

    info, source, preds = model(images, distortions)
    assert info.shape == (2, image_size, image_size)
    assert source.shape == (2, 1, image_size, image_size)
    assert preds.shape == (2, 3)

    loss = preds.sum()
    loss.backward()
    has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad


@pytest.mark.parametrize("mode,image_size,patch_size", [("small", 32, 8), ("small", 64, 16), ("large", 32, 8)])
def test_decoder_supports_arbitrary_image_size_and_backward(mode, image_size, patch_size):
    from components.Decoder import Decoder

    model = Decoder(
        image_size=image_size,
        patch_size=patch_size,
        embed_dim=16,
        in_channels=1,
        num_classes=3,
        num_heads=2,
        num_hidden_neurons=16,
        num_hidden_layers=1,
        transformer_activation=nn.ELU,
        feedforward_activation=nn.ELU,
        num_transformer_blocks=1,
        mode=mode,
        device=torch.device("cpu"),
        pretrained=False,
    )
    images = torch.randn(2, 1, image_size, image_size)
    distortions = torch.randn(2, 1, image_size, image_size)

    info, source, preds = model(images, distortions)
    assert info.shape == (2, 1)
    assert source.shape == (2, 1, image_size, image_size)
    assert preds.shape == (2, 3)

    loss = preds.sum()
    loss.backward()
    has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad


def test_decoder_invalid_mode_raises_value_error_and_default_pretrained_preserved():
    from components.Decoder import Decoder

    with pytest.raises(ValueError, match="mode"):
        Decoder(
            image_size=32,
            patch_size=8,
            embed_dim=16,
            in_channels=1,
            num_classes=3,
            num_heads=2,
            num_hidden_neurons=16,
            num_hidden_layers=1,
            transformer_activation=nn.ELU,
            feedforward_activation=nn.ELU,
            num_transformer_blocks=1,
            mode="invalid",
            device=torch.device("cpu"),
            pretrained=False,
        )

    class DummyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_stem = nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False)

        def forward(self, x):
            return torch.zeros(x.shape[0], 1000, device=x.device)

    with patch("components.Decoder.timm.create_model", return_value=DummyBackbone()) as mock_create:
        Decoder(
            image_size=32,
            patch_size=8,
            embed_dim=16,
            in_channels=1,
            num_classes=3,
            num_heads=2,
            num_hidden_neurons=16,
            num_hidden_layers=1,
            transformer_activation=nn.ELU,
            feedforward_activation=nn.ELU,
            num_transformer_blocks=1,
            mode="small",
            device=torch.device("cpu"),
        )
        assert mock_create.call_count == 2
        for call in mock_create.call_args_list:
            assert call.kwargs.get("pretrained") is True


def test_lensiformer_stacks_multiple_transformer_blocks_and_handles_zero_blocks():
    from components.Lensiformer import Lensiformer

    torch.manual_seed(0)
    model = Lensiformer(
        image_size=32,
        patch_size=8,
        embed_dim=16,
        in_channels=1,
        num_classes=3,
        num_heads=2,
        num_hidden_neurons=16,
        num_hidden_layers=1,
        transformer_activation=nn.ELU,
        feedforward_activation=nn.ELU,
        num_transformer_blocks=2,
        device=torch.device("cpu"),
    )
    model.eval()
    images = torch.randn(2, 1, 32, 32)
    distortions = torch.randn(2, 1, 32, 32)

    with torch.no_grad():
        _, _, out_before = model(images, distortions)
        for param in model.transformer_blocks[0].parameters():
            param.zero_()
        _, _, out_after = model(images, distortions)

    assert not torch.allclose(out_before, out_after), (
        "Zeroing the first TransformerLSABlock did not change output; blocks are not stacked."
    )

    model_zero = Lensiformer(
        image_size=32,
        patch_size=8,
        embed_dim=16,
        in_channels=1,
        num_classes=3,
        num_heads=2,
        num_hidden_neurons=16,
        num_hidden_layers=1,
        transformer_activation=nn.ELU,
        feedforward_activation=nn.ELU,
        num_transformer_blocks=0,
        device=torch.device("cpu"),
    )
    _, _, preds_zero = model_zero(images, distortions)
    assert preds_zero.shape == (2, 3)


def test_invert_lens_works_with_default_and_explicit_distortions():
    from components.Decoder import Decoder
    from components.Lensiformer import Lensiformer

    images = torch.randn(2, 1, 32, 32)
    distortions = torch.randn(2, 1, 32, 32)

    lens = Lensiformer(
        image_size=32,
        patch_size=8,
        embed_dim=16,
        in_channels=1,
        num_classes=3,
        num_heads=2,
        num_hidden_neurons=16,
        num_hidden_layers=1,
        transformer_activation=nn.ELU,
        feedforward_activation=nn.ELU,
        num_transformer_blocks=1,
        device=torch.device("cpu"),
    )
    info_default, src_default = lens.invert_lens(images)
    info_explicit, src_explicit = lens.invert_lens(images, distortions)
    assert info_default.shape == (2, 32, 32)
    assert src_default.shape == (2, 32, 32)
    assert info_explicit.shape == (2, 32, 32)
    assert src_explicit.shape == (2, 32, 32)

    dec = Decoder(
        image_size=32,
        patch_size=8,
        embed_dim=16,
        in_channels=1,
        num_classes=3,
        num_heads=2,
        num_hidden_neurons=16,
        num_hidden_layers=1,
        transformer_activation=nn.ELU,
        feedforward_activation=nn.ELU,
        num_transformer_blocks=1,
        mode="small",
        device=torch.device("cpu"),
        pretrained=False,
    )
    d_info_default, d_src_default = dec.invert_lens(images)
    d_info_explicit, d_src_explicit = dec.invert_lens(images, distortions)
    assert d_info_default.shape == (2, 1)
    assert d_src_default.shape == (2, 32, 32)
    assert d_info_explicit.shape == (2, 1)
    assert d_src_explicit.shape == (2, 32, 32)


def test_registered_buffers_track_device_and_meta_moves():
    from components.ChangedPhysicsInformedEncoder import ChangedPhysicsInformedEncoder
    from components.MultiLocallySelfAttention import MultiLocallySelfAttention
    from components.ShiftPatchTokenizer import ShiftPatchTokenizer
    from components.TransformerLSABlock import TransformerLSABlock

    mlsa = MultiLocallySelfAttention(16, 2, 16, torch.device("cpu"))
    assert "attention_mask" in dict(mlsa.named_buffers())
    mlsa_meta = mlsa.to("meta")
    assert mlsa_meta.attention_mask.device.type == "meta"

    enc_meta = ChangedPhysicsInformedEncoder(
        image_size=32,
        patch_size=8,
        embedding_dim=16,
        num_patches=16,
        num_heads=2,
        hidden_dim=16,
        transformer_block_activation_function=nn.ELU,
        num_transformer_block=1,
        device=torch.device("cpu"),
        k_max=1.2,
        k_min=0.8,
    )
    enc_buffers = dict(enc_meta.named_buffers())
    assert "imones" in enc_buffers
    assert "imones_1d" in enc_buffers
    enc_meta.to("meta")
    assert enc_meta.imones_1d.device.type == "meta"

    enc = ChangedPhysicsInformedEncoder(
        image_size=32,
        patch_size=8,
        embedding_dim=16,
        num_patches=16,
        num_heads=2,
        hidden_dim=16,
        transformer_block_activation_function=nn.ELU,
        num_transformer_block=1,
        device=torch.device("cpu"),
        k_max=1.2,
        k_min=0.8,
    )
    tok = ShiftPatchTokenizer(32, 16, 8, 1, "diagonal", device="cpu")
    block = TransformerLSABlock(16, 2, 16, 16, 1, nn.ELU, torch.device("cpu"))
    # Even if self.device was initialized differently, forward uses module parameter device cleanly
    tok.device = torch.device("meta")
    block.device = torch.device("meta")
    enc.device = torch.device("meta")
    x = torch.randn(2, 1, 32, 32)
    patches = tok(x)
    out = block(patches)
    k_sig, src = enc(x, patches, x)
    assert out.device == x.device
    assert k_sig.device == x.device
    assert src.device == x.device
