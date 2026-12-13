"""Regression tests for Physics.laplacian_2d / Physics.poisson_loss (issue #270).

Assumed grid: unit pixel spacing (h = 1), i.e. the five-point stencil is
    f[i+1,j] + f[i-1,j] + f[i,j+1] + f[i,j-1] - 4 * f[i,j]
with no 1/h^2 factor. The kernel carries no spacing term, so h = 1 by
construction.

Run from this subproject root (CPU only, no dataset needed):
    pytest tests/test_physics_laplacian.py -q
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ssl_components.utils import Physics  # noqa: E402

N = 64


def _quadratic(dtype=torch.float64):
    """psi = x^2 + y^2 on a 64x64 grid: laplacian(psi) = 4 exactly."""
    y, x = torch.meshgrid(
        torch.arange(N, dtype=dtype), torch.arange(N, dtype=dtype), indexing="ij"
    )
    return (x ** 2 + y ** 2).view(1, 1, N, N)


def _interior(t):
    return t[..., 1:-1, 1:-1]


def test_laplacian_of_quadratic_is_four_on_interior():
    lap = _interior(Physics().laplacian_2d(_quadratic()))
    assert lap.shape == (1, 1, N - 2, N - 2)
    assert torch.allclose(lap, torch.full_like(lap, 4.0), atol=1e-10), (
        f"interior Laplacian must be 4, got min={lap.min().item():.4f} "
        f"max={lap.max().item():.4f}"
    )


def test_constant_offset_does_not_change_interior_laplacian():
    p = Physics()
    base = _interior(p.laplacian_2d(_quadratic()))
    shifted = _interior(p.laplacian_2d(_quadratic() + 100.0))
    assert torch.allclose(base, shifted, atol=1e-10), (
        f"constant offset changed the interior Laplacian by "
        f"{(base - shifted).abs().max().item():.6f}"
    )


def test_poisson_residual_is_zero_for_kappa_two():
    psi = _quadratic()
    kappa = torch.full_like(psi, 2.0)  # laplacian(psi) = 4 = 2 * kappa
    loss = Physics().poisson_loss(psi, kappa).item()
    assert loss < 1e-16, f"residual for a consistent (psi, kappa) pair should be 0, got {loss}"


def test_poisson_residual_is_one_for_kappa_two_point_five():
    psi = _quadratic()
    kappa = torch.full_like(psi, 2.5)  # residual 4 - 5 = -1, so MSE = 1
    loss = Physics().poisson_loss(psi, kappa).item()
    assert abs(loss - 1.0) < 1e-9, f"residual for kappa=2.5 should be 1.0, got {loss}"


def test_float32_batch_backpropagates_finite_gradients():
    # laplacian_2d() uses a single-channel 3x3 kernel, so the field is (B, 1, H, W).
    psi = _quadratic(torch.float32).repeat(2, 1, 1, 1).requires_grad_(True)
    kappa = torch.full_like(psi, 2.5)
    loss = Physics().poisson_loss(psi, kappa)
    loss.backward()
    assert psi.grad is not None
    assert psi.grad.shape == psi.shape
    assert torch.isfinite(psi.grad).all(), "gradients contain inf/NaN"
    assert psi.grad.abs().sum().item() > 0, "gradients are all zero"


def test_laplacian_preserves_shape():
    psi = torch.rand(4, 1, 33, 47)
    assert Physics().laplacian_2d(psi).shape == psi.shape
