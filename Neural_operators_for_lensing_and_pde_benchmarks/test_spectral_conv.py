"""Checks that SpectralConv2d applies each weight to the same frequency on every grid size.

The training scripts download data on import, so only the class itself is loaded.
Run with: python -m pytest test_spectral_conv.py
"""
import ast
from pathlib import Path

import pytest
import torch
import torch.nn as nn

SCRIPTS = ["train_darcy.py", "train_ns.py", "train_darcy_pooling_ablation.py"]
MODES = 5


def load_spectral_conv(script):
    tree = ast.parse((Path(__file__).parent / script).read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SpectralConv2d"]
    namespace = {"torch": torch, "nn": nn}
    exec(compile(tree, script, "exec"), namespace)
    return namespace["SpectralConv2d"]


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("res", [4, 5, 8, 16, 32])  # U-FNO pools 16 -> 8 -> 4
def test_weights_keep_their_frequency(script, res):
    layer = load_spectral_conv(script)(1, 1, MODES, MODES)
    # label every row of weights: 10 + k for frequency k >= 0, and k for k < 0
    rows = torch.arange(MODES, dtype=torch.float32).view(1, 1, MODES, 1)
    with torch.no_grad():
        layer.w1_re.copy_((10 + rows).expand_as(layer.w1_re)); layer.w1_im.zero_()
        layer.w2_re.copy_((rows - MODES).expand_as(layer.w2_re)); layer.w2_im.zero_()

        impulse = torch.zeros(1, 1, res, res)
        impulse[..., 0, 0] = res  # every Fourier coefficient is 1 with norm="ortho"
        applied = torch.fft.rfft2(layer(impulse), norm="ortho")[0, 0, :, 1].real

    freqs = [int(k) for k in torch.fft.fftfreq(res, d=1.0 / res)]
    expected = [10 + k if 0 <= k < MODES else k if -MODES <= k < 0 else 0 for k in freqs]
    torch.testing.assert_close(applied, torch.tensor(expected, dtype=torch.float32), atol=1e-4, rtol=0)
