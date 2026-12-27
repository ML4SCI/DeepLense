import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _ensure_fastai_modules():
    """Provide minimal fastai stubs only when fastai is not installed."""
    if importlib.util.find_spec("fastai") is not None:
        return

    class _MockResBlock(nn.Module):
        def __init__(self, expansion, ni, nf, stride=1, sa=False, act_cls=nn.ReLU, **kwargs):
            super().__init__()
            if kwargs:
                raise TypeError(f"Unexpected ResBlock kwargs: {sorted(kwargs)}")
            out_ch = nf * expansion
            self.conv = nn.Conv2d(ni * expansion, out_ch, 3, stride=stride, padding=1)
            self.act = act_cls() if callable(act_cls) else nn.ReLU()

        def forward(self, x):
            return self.act(self.conv(x))

    class _Datasets:
        pass

    fastai_pkg = types.ModuleType("fastai")
    basics = types.ModuleType("fastai.basics")
    vision = types.ModuleType("fastai.vision")
    vision_all = types.ModuleType("fastai.vision.all")
    data_pkg = types.ModuleType("fastai.data")
    data_core = types.ModuleType("fastai.data.core")

    basics.math = math
    basics.torch = torch
    basics.F = F
    basics.nn = nn
    basics.defaults = types.SimpleNamespace(activation=nn.ReLU)
    basics.delegates = lambda *args, **kwargs: (lambda fn: fn)
    basics.Flatten = nn.Flatten
    basics.init_linear = lambda *args, **kwargs: None
    basics.init_cnn = lambda *args, **kwargs: None
    basics.ResBlock = _MockResBlock
    data_core.Datasets = _Datasets

    sys.modules.setdefault("fastai", fastai_pkg)
    sys.modules.setdefault("fastai.basics", basics)
    sys.modules.setdefault("fastai.vision", vision)
    sys.modules.setdefault("fastai.vision.all", vision_all)
    sys.modules.setdefault("fastai.data", data_pkg)
    sys.modules.setdefault("fastai.data.core", data_core)


_ensure_fastai_modules()

from data.custom_datasets import RegressionNumpyArrayDataset
from models.xresnet_hybrid import (
    FastDeconv,
    isqrt_newton_schulz_autograd_batch,
    xresnet_hybrid18,
    xresnet_hybrid101,
)


def test_fastdeconv_grouped_forward_backward_and_eval():
    """FastDeconv with groups > 1 must not raise NameError and must backprop cleanly."""
    layer = FastDeconv(4, 4, kernel_size=3, padding=1, groups=2)
    x = torch.randn(2, 4, 10, 10, requires_grad=True)

    out = layer(x)
    assert out.shape == (2, 4, 10, 10)
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert x.grad is not None
    assert layer.weight.grad is not None

    layer.eval()
    with torch.no_grad():
        eval_out = layer(x.detach())
    assert eval_out.shape == (2, 4, 10, 10)
    assert torch.isfinite(eval_out).all()


@pytest.mark.parametrize("groups", [1, 2])
def test_fastdeconv_without_bias_supports_train_and_eval(groups):
    """FastDeconv(..., bias=False) must work without TypeError on None bias."""
    layer = FastDeconv(4, 4, kernel_size=3, padding=1, groups=groups, bias=False)
    x = torch.randn(2, 4, 8, 8)
    out = layer(x)
    assert out.shape == (2, 4, 8, 8)

    layer.eval()
    with torch.no_grad():
        eval_out = layer(x)
    assert eval_out.shape == (2, 4, 8, 8)


def test_fastdeconv_uses_modern_addmm_without_deprecation_warning():
    """FastDeconv should not emit PyTorch deprecated positional addmm/baddbmm warnings."""
    import warnings

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        for groups, ch in [(1, 2), (2, 4)]:
            layer = FastDeconv(ch, ch, kernel_size=3, padding=1, groups=groups)
            _ = layer(torch.randn(2, ch, 8, 8))

    addmm_warnings = [w for w in recorded if "addmm" in str(w.message).lower() or "baddbmm" in str(w.message).lower()]
    assert len(addmm_warnings) == 0


def test_isqrt_newton_schulz_autograd_batch_inverts_spd_covariance():
    """Batched inverse square root Z must satisfy Z @ A @ Z ~= I for SPD batches."""
    raw = torch.randn(3, 6, 4)
    spd = torch.bmm(raw.transpose(1, 2), raw) + 0.5 * torch.eye(4).unsqueeze(0)

    z = isqrt_newton_schulz_autograd_batch(spd, numIters=10)
    approx_identity = z.bmm(spd).bmm(z)
    expected = torch.eye(4).unsqueeze(0).expand_as(approx_identity)
    assert torch.allclose(approx_identity, expected, atol=1e-3, rtol=1e-3)


def test_xresnet_hybrid101_accepts_device_kwarg_and_runs_forward():
    """Passing device= (as in train.py/inference.py) must not leak into ResBlock kwargs."""
    model = xresnet_hybrid101(n_out=1, sa=False, c_in=1, device="cpu")
    assert all(p.device == torch.device("cpu") for p in model.parameters())

    x = torch.randn(2, 1, 32, 32)
    out = model(x)
    assert out.shape == (2, 1)

    model_18 = xresnet_hybrid18(n_out=1, c_in=1)
    assert model_18(x).shape == (2, 1)


def test_dataset_defaults_indexes_none_uses_all_samples():
    """RegressionNumpyArrayDataset(..., indexes=None) must preserve full dataset length N."""
    images = np.random.randint(1, 100, size=(5, 1, 16, 16), dtype=np.uint16)
    labels = np.array([[1.0], [10.0], [100.0], [2.5], [50.0]], dtype=np.float32)

    ds = RegressionNumpyArrayDataset(images, labels)
    assert len(ds) == 5

    sample_img, sample_lbl = ds[2]
    assert sample_img.shape == (1, 16, 16)
    assert torch.isclose(sample_lbl.squeeze(), torch.tensor(2.0, dtype=torch.float32))


def test_dataset_handles_constant_image_without_nan_and_rejects_nonpositive_label():
    """Constant images must not produce NaNs; non-positive labels for log10 must raise ValueError."""
    images = np.zeros((2, 1, 8, 8), dtype=np.float32)
    labels = np.array([[10.0], [0.0]], dtype=np.float32)

    ds = RegressionNumpyArrayDataset(images, labels, indexes=[0, 1])
    img0, lbl0 = ds[0]
    assert torch.isfinite(img0).all()
    assert torch.all(img0 == 0.0)
    assert torch.isclose(lbl0.squeeze(), torch.tensor(1.0, dtype=torch.float32))

    with pytest.raises(ValueError, match="positive"):
        _ = ds[1]
