import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.unet_all import SelfAttention as SelfAttentionAll
from models.unet_all import UNet_all_conditional
from models.unet_sa import (
    SelfAttention,
    UNet,
    UNet_ae_conditional,
    UNet_conditional,
    UNet_linear_conditional,
    UNet_mass_em_conditional,
)


def _make_config(
    device="cpu",
    input_channels=1,
    output_channels=1,
    time_emb=128,
    num_classes=3,
):
    return SimpleNamespace(
        device=device,
        unet=SimpleNamespace(
            input_channels=input_channels,
            output_channels=output_channels,
            time_emb=time_emb,
        ),
        data=SimpleNamespace(num_classes=num_classes),
    )


class _DummyAE(nn.Module):
    def __init__(self, emb_dim=128):
        super().__init__()
        self.proj = nn.Linear(1, emb_dim)

    def encode(self, y):
        return self.proj(y)


def test_unet_init_supports_both_config_and_explicit_args():
    cfg = _make_config(device="cpu", input_channels=2, output_channels=3, time_emb=64)
    model_from_cfg = UNet(cfg)
    model_explicit = UNet(c_in=2, c_out=3, time_dim=64)

    x = torch.randn(2, 2, 16, 16)
    t = torch.tensor([1, 5], dtype=torch.long)

    out_cfg = model_from_cfg(x, t)
    out_exp = model_explicit(x, t)

    assert out_cfg.shape == (2, 3, 16, 16)
    assert out_exp.shape == (2, 3, 16, 16)

    loss = out_exp.sum()
    loss.backward()
    assert model_explicit.inc.double_conv[0].weight.grad is not None


def test_unet_rejects_invalid_channel_or_time_dim():
    with pytest.raises((TypeError, ValueError)):
        UNet(c_in=0, c_out=1, time_dim=128)
    with pytest.raises((TypeError, ValueError)):
        UNet(c_in=1, c_out=0, time_dim=128)
    with pytest.raises((TypeError, ValueError)):
        UNet(c_in=1, c_out=1, time_dim=0)
    with pytest.raises((TypeError, ValueError)):
        UNet(c_in=1, c_out=1, time_dim=127)


@pytest.mark.parametrize(
    "builder,call_fn",
    [
        (
            lambda cfg: UNet(cfg),
            lambda m: m(torch.randn(2, 1, 16, 16), torch.tensor([1, 2])),
        ),
        (
            lambda cfg: UNet_conditional(cfg),
            lambda m: m(
                torch.randn(2, 1, 16, 16),
                torch.tensor([1, 2]),
                torch.tensor([0, 1], dtype=torch.long),
            ),
        ),
        (
            lambda cfg: UNet_ae_conditional(cfg, _DummyAE(cfg.unet.time_emb)),
            lambda m: m(
                torch.randn(2, 1, 16, 16),
                torch.tensor([1, 2]),
                torch.randn(2, 1),
            ),
        ),
        (
            lambda cfg: UNet_linear_conditional(cfg),
            lambda m: m(
                torch.randn(2, 1, 16, 16),
                torch.tensor([1, 2]),
                torch.tensor([0, 1], dtype=torch.long),
            ),
        ),
        (
            lambda cfg: UNet_mass_em_conditional(cfg),
            lambda m: m(
                torch.randn(2, 1, 16, 16),
                torch.tensor([1, 2]),
                torch.randn(2, 1),
            ),
        ),
        (
            lambda cfg: UNet_all_conditional(cfg),
            lambda m: m(
                torch.randn(2, 1, 16, 16),
                torch.tensor([1, 2]),
                torch.randn(2, 1),
                torch.randn(2, 1),
                torch.randn(2, 1),
                torch.randn(2, 1),
            ),
        ),
    ],
)
def test_pos_encoding_follows_input_tensor_device_when_config_device_differs(builder, call_fn):
    # Configs in cfg/*.yaml default to device='cuda', so CPU execution or .to('cpu')
    # must use t.device rather than stale config.device string attributes.
    cfg = _make_config(device="cuda", input_channels=1, output_channels=1, time_emb=128)
    model = builder(cfg).to("cpu")
    out = call_fn(model)
    assert out.shape == (2, 1, 16, 16)
    assert out.device.type == "cpu"


@pytest.mark.parametrize("attn_cls", [SelfAttention, SelfAttentionAll])
def test_self_attention_supports_nonsquare_and_noncontiguous_inputs(attn_cls):
    attn = attn_cls(64)
    x_rect = torch.randn(2, 64, 8, 12)
    out_rect = attn(x_rect)
    assert out_rect.shape == x_rect.shape

    x_noncontig = torch.randn(2, 12, 8, 64).permute(0, 3, 2, 1)
    assert not x_noncontig.is_contiguous()
    out_noncontig = attn(x_noncontig)
    assert out_noncontig.shape == x_noncontig.shape


@pytest.mark.parametrize("attn_cls", [SelfAttention, SelfAttentionAll])
def test_self_attention_preserves_square_input_semantics(attn_cls):
    attn = attn_cls(64)
    attn.eval()
    x = torch.randn(2, 64, 8, 8)
    with torch.no_grad():
        actual = attn(x)
        flat = x.view(-1, 64, 64).swapaxes(1, 2)
        ln = attn.ln(flat)
        mha_out, _ = attn.mha(ln, ln, ln)
        mha_out = mha_out + flat
        ff_out = attn.ff_self(mha_out) + mha_out
        expected = ff_out.swapaxes(2, 1).view(-1, 64, 8, 8)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_unet_nonsquare_spatial_resolution():
    model = UNet(c_in=1, c_out=1, time_dim=128)
    x = torch.randn(2, 1, 24, 32)
    t = torch.tensor([3, 7], dtype=torch.long)
    out = model(x, t)
    assert out.shape == (2, 1, 24, 32)


def test_conditional_unets_support_unconditional_cfg_none_inputs():
    cfg = _make_config(device="cpu", input_channels=1, output_channels=1, time_emb=128)
    x = torch.randn(2, 1, 16, 16)
    t = torch.tensor([1, 4], dtype=torch.long)

    m_cond = UNet_conditional(cfg)
    assert m_cond(x, t, None).shape == (2, 1, 16, 16)

    m_ae = UNet_ae_conditional(cfg, _DummyAE(128))
    assert m_ae(x, t, None).shape == (2, 1, 16, 16)

    m_lin = UNet_linear_conditional(cfg)
    assert m_lin(x, t, None).shape == (2, 1, 16, 16)

    m_mass = UNet_mass_em_conditional(cfg)
    assert m_mass(x, t, None).shape == (2, 1, 16, 16)

    m_all = UNet_all_conditional(cfg)
    assert m_all(x, t, None, None, None, None).shape == (2, 1, 16, 16)
