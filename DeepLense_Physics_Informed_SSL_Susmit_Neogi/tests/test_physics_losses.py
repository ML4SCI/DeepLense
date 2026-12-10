"""Regression tests for the physics losses in ssl_components/utils.py (issue #270).

Runnable two ways:
    pytest tests/test_physics_losses.py
    python tests/test_physics_losses.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ssl_components.utils import Physics  # noqa: E402


def _quadratic_potential(h=32, w=32, dtype=torch.float64):
    """psi = x^2 + y^2 on unit pixel spacing: Laplacian is exactly 4."""
    y, x = torch.meshgrid(
        torch.arange(h, dtype=dtype), torch.arange(w, dtype=dtype), indexing="ij"
    )
    return (x**2 + y**2).view(1, 1, h, w)


def _interior(t):
    return t[..., 1:-1, 1:-1]


def test_laplacian_of_quadratic_is_constant_four():
    lap = _interior(Physics().laplacian_2d(_quadratic_potential()))
    assert torch.allclose(lap, torch.full_like(lap, 4.0), atol=1e-10), (
        f"interior Laplacian should be 4 everywhere, got "
        f"min {lap.min().item():.4f} max {lap.max().item():.4f}"
    )


def test_laplacian_is_additive_in_the_interior():
    psi1 = _quadratic_potential()
    y, x = torch.meshgrid(
        torch.arange(32, dtype=torch.float64), torch.arange(32, dtype=torch.float64), indexing="ij"
    )
    psi2 = (x**3 - 2.0 * y**2).view(1, 1, 32, 32)
    lap = Physics().laplacian_2d
    lhs = _interior(lap(psi1 + psi2))
    rhs = _interior(lap(psi1)) + _interior(lap(psi2))
    assert torch.allclose(lhs, rhs, atol=1e-9), "Laplacian must be additive on interior pixels"


def test_laplacian_is_invariant_to_a_constant_offset_in_the_interior():
    psi = _quadratic_potential()
    lap = Physics().laplacian_2d
    base = _interior(lap(psi))
    shifted = _interior(lap(psi + 100.0))
    assert torch.allclose(base, shifted, atol=1e-9), (
        "adding a constant must not change the interior Laplacian"
    )


def test_laplacian_is_homogeneous_in_the_interior():
    psi = _quadratic_potential()
    lap = Physics().laplacian_2d
    assert torch.allclose(_interior(lap(3.0 * psi)), 3.0 * _interior(lap(psi)), atol=1e-9)


def test_poisson_loss_zero_for_consistent_pair():
    psi = _quadratic_potential()
    kappa = torch.full_like(psi, 2.0)  # nabla^2 psi = 4 = 2 * kappa
    assert Physics().poisson_loss(psi, kappa).item() < 1e-20


def test_poisson_loss_detects_wrong_kappa():
    psi = _quadratic_potential()
    kappa = torch.full_like(psi, 0.0)
    assert abs(Physics().poisson_loss(psi, kappa).item() - 16.0) < 1e-10


def test_poisson_loss_rejects_tiny_fields():
    psi = torch.zeros(1, 1, 2, 2, dtype=torch.float64)
    try:
        Physics().poisson_loss(psi, psi)
    except ValueError:
        return
    raise AssertionError("expected ValueError for a 2x2 field")


def test_float32_gradients_are_finite_at_64():
    psi = _quadratic_potential(64, 64, dtype=torch.float32).requires_grad_(True)
    kappa = (2.0 + 0.01 * torch.randn(1, 1, 64, 64)).requires_grad_(True)
    loss = Physics().poisson_loss(psi, kappa)
    assert torch.isfinite(loss).all(), f"loss is not finite: {loss.item()}"
    loss.backward()
    for name, t in (("psi", psi), ("kappa", kappa)):
        assert t.grad is not None, f"{name}.grad is None"
        assert torch.isfinite(t.grad).all(), f"{name}.grad has non-finite entries"
        assert t.grad.abs().sum().item() > 0.0, f"{name}.grad is all zeros"


def test_poisson_loss_handles_a_batch():
    psi = _quadratic_potential(32, 32).repeat(2, 1, 1, 1).requires_grad_(True)
    kappa = torch.full_like(psi, 2.0)
    loss = Physics().poisson_loss(psi, kappa)
    assert loss.item() < 1e-20
    loss.backward()
    assert psi.grad is not None and psi.grad.shape == psi.shape
    assert torch.isfinite(psi.grad).all()


def test_substructure_sparsity_loss_is_callable_on_an_instance():
    a = torch.zeros(1, 1, 4, 4)
    b = torch.ones(1, 1, 4, 4)
    value = Physics().substructure_sparsity_loss(a, b)
    assert abs(value.item() - 1.0) < 1e-6


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
