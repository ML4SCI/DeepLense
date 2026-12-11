"""Regression tests for Conditional_diffusion/evaluation.py."""

import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

COND_DIFF_DIR = Path(__file__).resolve().parents[1]
if str(COND_DIFF_DIR) not in sys.path:
    sys.path.insert(0, str(COND_DIFF_DIR))

import evaluation


def test_msssim_torch_no_nan_on_anticorrelated_images():
    """Anti-correlated inputs produce negative s_l / mcs and must not yield NaN."""
    x = torch.linspace(0.0, 1.0, 64 * 64, dtype=torch.float32).reshape(1, 1, 64, 64)
    y = 1.0 - x

    score = evaluation.msssim_torch(x, y)

    assert score.shape == (1,)
    assert torch.isfinite(score).all(), f"Expected finite MS-SSIM score, got {score}"
    assert (score >= 0.0).all() and (score <= 1.0).all()


def test_msssim_torch_mixed_batch_preserves_valid_sample_and_avoids_nan():
    """An anti-correlated sample in a batch must not produce NaN or alter valid samples."""
    torch.manual_seed(0)
    valid_target = torch.rand(1, 1, 64, 64, dtype=torch.float32)
    valid_pred = (valid_target + 0.05 * torch.randn_like(valid_target)).clamp(0.0, 1.0)

    anti_target = torch.linspace(0.0, 1.0, 64 * 64, dtype=torch.float32).reshape(1, 1, 64, 64)
    anti_pred = 1.0 - anti_target

    pred_batch = torch.cat([valid_pred, anti_pred], dim=0)
    target_batch = torch.cat([valid_target, anti_target], dim=0)

    batch_scores = evaluation.msssim_torch(pred_batch, target_batch)
    single_valid_score = evaluation.msssim_torch(valid_pred, valid_target)

    assert torch.isfinite(batch_scores).all(), f"Expected all finite scores, got {batch_scores}"
    assert torch.allclose(batch_scores[0:1], single_valid_score, atol=1e-6)
    assert 0.9 < batch_scores[0].item() <= 1.0
    assert 0.0 <= batch_scores[1].item() < 0.1


def test_msssim_torch_identical_and_positively_correlated_unchanged():
    """Identical images score ~1.0 and positively correlated inputs behave as expected."""
    torch.manual_seed(42)
    img = torch.rand(2, 1, 64, 64, dtype=torch.float32)
    noisy = (img + 0.02 * torch.randn_like(img)).clamp(0.0, 1.0)

    identical_score = evaluation.msssim_torch(img, img)
    noisy_score = evaluation.msssim_torch(noisy, img)

    assert torch.allclose(identical_score, torch.ones(2), atol=1e-5)
    assert torch.isfinite(noisy_score).all()
    assert (noisy_score > 0.95).all() and (noisy_score < 1.0).all()


def test_msssim_torch_edge_cases_batch1_nonsquare_multichannel_levels1():
    """Supports batch size 1, non-square tensors, multi-channel images, and levels=1..5."""
    torch.manual_seed(7)
    x_nonsquare = torch.rand(1, 1, 64, 96, dtype=torch.float32)
    y_nonsquare = 1.0 - x_nonsquare
    score_ns = evaluation.msssim_torch(x_nonsquare, y_nonsquare)
    assert score_ns.shape == (1,)
    assert torch.isfinite(score_ns).all()

    x_rgb = torch.rand(2, 3, 64, 64, dtype=torch.float32)
    score_rgb = evaluation.msssim_torch(x_rgb, 1.0 - x_rgb)
    assert score_rgb.shape == (2,)
    assert torch.isfinite(score_rgb).all()

    score_l1 = evaluation.msssim_torch(x_nonsquare, y_nonsquare, levels=1)
    assert score_l1.shape == (1,)
    assert torch.isfinite(score_l1).all()


@pytest.mark.parametrize("bad_levels", [0, -1, 6])
def test_msssim_torch_rejects_invalid_levels(bad_levels):
    x = torch.rand(1, 1, 64, 64)
    with pytest.raises(ValueError, match="levels"):
        evaluation.msssim_torch(x, x, levels=bad_levels)


def test_msssim_torch_rejects_shape_mismatch_and_non_4d():
    x = torch.rand(1, 1, 64, 64)
    with pytest.raises(ValueError, match="shape"):
        evaluation.msssim_torch(x, torch.rand(1, 1, 32, 32))
    with pytest.raises(ValueError, match="4D"):
        evaluation.msssim_torch(torch.rand(1, 64, 64), torch.rand(1, 64, 64))


def test_msssim_torch_rejects_too_small_spatial_dims():
    x = torch.rand(1, 1, 8, 8)
    with pytest.raises(ValueError, match="spatial"):
        evaluation.msssim_torch(x, x, levels=5)


def test_evaluate_sr_does_not_poison_average_with_nan():
    """evaluate_sr returns finite msssim_avg even when a sample is anti-correlated."""
    grad = torch.linspace(0.0, 1.0, 64 * 64, dtype=torch.float32).reshape(1, 1, 64, 64)
    # evaluate_sr maps high_res from [-1, 1] -> [0, 1] via (hr + 1) / 2
    hr_batch = torch.cat([2.0 * grad - 1.0, 2.0 * grad - 1.0], dim=0)
    lr_batch = torch.cat([grad, 1.0 - grad], dim=0)

    loader = DataLoader(TensorDataset(hr_batch, lr_batch), batch_size=2)
    dummy_model = torch.nn.Identity()

    def mock_sampler(model, x_cond):
        return x_cond

    psnr_avg, ssim_avg, msssim_avg, mae_avg, mse_avg = evaluation.evaluate_sr(
        ema_model=dummy_model,
        sample_epsilon_conditional=mock_sampler,
        test_loader=loader,
        DEVICE="cpu",
        MAX_SAMPLES=2,
    )

    assert torch.isfinite(torch.tensor(psnr_avg))
    assert torch.isfinite(torch.tensor(ssim_avg))
    assert torch.isfinite(torch.tensor(msssim_avg)), f"Expected finite msssim_avg, got {msssim_avg}"
    assert torch.isfinite(torch.tensor(mae_avg))
    assert torch.isfinite(torch.tensor(mse_avg))
    assert 0.0 <= msssim_avg <= 1.0
