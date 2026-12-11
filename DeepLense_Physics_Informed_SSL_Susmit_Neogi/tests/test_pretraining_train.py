import pytest
import torch

from experiments.pretraining import train as pretrain_module
from ssl_components.model import LensModel


def test_pretraining_module_imports_without_dataset():
    assert hasattr(pretrain_module, "preprocess_lens_image")
    assert hasattr(pretrain_module, "physics_reconstruction_loss")


def test_preprocess_lens_image_preserves_shape_and_range():
    img = torch.rand(1, 64, 64)
    out = pretrain_module.preprocess_lens_image(img)
    assert out.shape == (1, 64, 64)
    assert out.device == img.device
    assert torch.isfinite(out).all()


def test_physics_reconstruction_loss_backward():
    model = LensModel(image_size=64, patch_size=16, in_channels=1)
    preprocessed = torch.rand(2, 1, 64, 64)
    raw = torch.randn(2, 1, 64, 64)
    loss = pretrain_module.physics_reconstruction_loss(model, (preprocessed, raw))
    loss.backward()
    assert torch.isfinite(loss)
