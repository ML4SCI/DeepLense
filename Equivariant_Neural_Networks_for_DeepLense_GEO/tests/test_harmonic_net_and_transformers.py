import importlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _ensure_package_stubs():
    """Allow importing pure-PyTorch subpackages when optional e2cnn is absent."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    if importlib.util.find_spec("e2cnn") is not None:
        return

    models_dir = PROJECT_ROOT / "models"
    if "models" not in sys.modules:
        models_pkg = types.ModuleType("models")
        models_pkg.__path__ = [str(models_dir)]
        sys.modules["models"] = models_pkg

    reg_dir = models_dir / "regression"
    if "models.regression" not in sys.modules:
        reg_pkg = types.ModuleType("models.regression")
        reg_pkg.__path__ = [str(reg_dir)]
        sys.modules["models.regression"] = reg_pkg


_ensure_package_stubs()


@pytest.mark.parametrize(
    "pkg",
    ["models.harmonic_net", "models.regression.harmonic_net"],
)
def test_conv2d_and_interpolation_weights_handle_default_none_n_rings(pkg):
    hnet_modules = importlib.import_module(f"{pkg}.hnet_modules")
    hnet_ops = importlib.import_module(f"{pkg}.hnet_ops")

    conv = hnet_modules.Conv2d(1, 4, kernel_size=5, padding=2, n_rings=None)
    assert all(p.dtype == torch.float32 for p in conv.parameters())

    weights = hnet_ops.get_interpolation_weights(5, 0, n_rings=None)
    assert weights.shape == (2, 101, 25)
    assert np.allclose(weights.sum(axis=2), 1.0, atol=1e-6)

    x = torch.randn(2, 16, 16, 1, 1, 1)
    y = conv(x)
    assert y.shape == (2, 16, 16, 2, 2, 4)

    with pytest.raises(ValueError):
        hnet_modules.Conv2d(1, 4, kernel_size=5, n_rings=0)
    with pytest.raises(ValueError):
        hnet_ops.get_interpolation_weights(5, 0, n_rings=0)


@pytest.mark.parametrize(
    "pkg",
    ["models.harmonic_net", "models.regression.harmonic_net"],
)
def test_conv2d_init_phase_dict_supports_tuple_max_order(pkg):
    hnet_modules = importlib.import_module(f"{pkg}.hnet_modules")

    phase_dict = hnet_modules.Conv2d.init_phase_dict(2, 4, (0, 1))
    assert set(phase_dict.keys()) == {-1, 0, 1}
    assert all(p.shape == (1, 1, 2, 4) for p in phase_dict.values())
    assert all(p.dtype == torch.float32 for p in phase_dict.values())


@pytest.mark.parametrize(
    "pkg",
    ["models.harmonic_net", "models.regression.harmonic_net"],
)
def test_hnet_supports_custom_filter_counts_and_default_n_rings(pkg):
    hnet_mod = importlib.import_module(f"{pkg}.hnet")

    args = types.SimpleNamespace(
        n_filters=4,
        filter_gain=2,
        batch_size=2,
        filter_size=5,
        n_classes=3,
        std_mult=0.4,
        n_rings=None,
    )
    model = hnet_mod.HNet(args)
    x = torch.randn(2, 1, 32, 32)
    out = model(x)

    assert out.shape == (2, 3)
    assert out.device == x.device
    assert out.dtype == torch.float32
    out.sum().backward()
    assert model.bias.grad is not None
    assert torch.isfinite(model.bias.grad).all()


@pytest.mark.parametrize(
    "pkg",
    ["models.harmonic_net", "models.regression.harmonic_net"],
)
def test_hnet_preserves_cpu_device_and_float64_dtype(pkg):
    hnet_mod = importlib.import_module(f"{pkg}.hnet")

    args = types.SimpleNamespace(
        n_filters=8,
        filter_gain=2,
        batch_size=2,
        filter_size=3,
        n_classes=3,
        std_mult=0.4,
        n_rings=2,
    )
    model = hnet_mod.HNet(args).double()
    x = torch.randn(2, 1, 24, 24, dtype=torch.float64)
    out = model(x)

    assert out.shape == (2, 3)
    assert out.dtype == torch.float64
    assert out.device == x.device
    out.sum().backward()
    assert model.bias.grad is not None
    assert model.conv2d_1_nf.weights_dict_0.grad is not None
    assert model.conv2d_nf_nf.weights_dict_1.grad is not None
    assert torch.isfinite(model.conv2d_1_nf.weights_dict_0.grad).all()


@pytest.mark.parametrize(
    "pkg",
    ["models.equivariant_transformers", "models.regression.equivariant_transformers"],
)
def test_scale_y_uses_scaley_grid_and_runs_with_transformer_cnn(pkg):
    coordinates = importlib.import_module(f"{pkg}.coordinates")
    networks = importlib.import_module(f"{pkg}.networks")
    transformers = importlib.import_module(f"{pkg}.transformers")

    scale_y = transformers.ScaleY(networks.EquivariantPosePredictor, 1, 8, kernel_size=3)
    assert scale_y.coords is coordinates.scaley_grid
    assert scale_y.coords is not coordinates.scalex_grid

    backbone = networks.BasicCNN(
        input_channels=1, output_size=3, nf=4, pad_mode=("constant", "constant")
    )
    cnn = networks.TransformerCNN(net=backbone, transformer=scale_y, coords=coordinates.identity_grid)
    x = torch.randn(2, 1, 32, 32)
    out, tf_out = cnn(x, tf_output=True)

    assert out.shape == (2, 3)
    mat = tf_out["transform"].transform
    assert torch.allclose(mat[:, 0, 0], torch.ones(2))
    assert torch.all(mat[:, 1, 1] > 0)
    out.sum().backward()
    assert scale_y.predictor.bias_u.grad is not None


@pytest.mark.parametrize(
    "pkg",
    ["models.equivariant_transformers", "models.regression.equivariant_transformers"],
)
def test_direct_pose_predictor_uses_bn2_and_respects_eval_mode(pkg):
    networks = importlib.import_module(f"{pkg}.networks")

    predictor = networks.DirectPosePredictor(in_channels=1, nf=4, kernel_size=3, num_outputs=2)
    x = torch.randn(3, 1, 16, 16)
    coords, _ = predictor(x)
    loss = sum(c.sum() for c in coords)
    loss.backward()

    assert predictor.bn2.weight.grad is not None
    assert predictor.bn2.bias.grad is not None

    mean_before = predictor.bn2.running_mean.clone()
    var_before = predictor.bn2.running_var.clone()
    predictor.eval()
    with torch.no_grad():
        predictor(x * 10.0 + 5.0)
    assert torch.equal(predictor.bn2.running_mean, mean_before)
    assert torch.equal(predictor.bn2.running_var, var_before)
