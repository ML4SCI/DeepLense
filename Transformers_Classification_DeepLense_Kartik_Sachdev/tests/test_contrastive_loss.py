"""Regression tests for self_supervised/losses/contrastive_loss.py."""

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from self_supervised.losses import contrastive_loss as cl


@pytest.mark.parametrize("cur_batch_size", [8, 4, 10])
def test_simclr_loss_handles_variable_and_trailing_batch_sizes(cur_batch_size):
    """SimCLR_Loss must handle trailing or variable batch sizes without shape errors."""
    loss_fn = cl.SimCLR_Loss(batch_size=8, temperature=0.5)
    assert "mask" in dict(loss_fn.named_buffers())
    assert "mask" not in loss_fn.state_dict()

    z_i = torch.randn(cur_batch_size, 16, requires_grad=True)
    z_j = torch.randn(cur_batch_size, 16, requires_grad=True)

    loss = loss_fn(z_i, z_j)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
    assert z_i.grad is not None and torch.isfinite(z_i.grad).all()
    assert z_j.grad is not None and torch.isfinite(z_j.grad).all()


def test_simclr_loss_identical_pairs_lower_than_random_and_validates_inputs():
    """Aligned positive pairs yield lower loss than mismatched views, and invalid inputs raise."""
    torch.manual_seed(0)
    loss_fn = cl.SimCLR_Loss(batch_size=4, temperature=0.5)
    eye_feats = torch.eye(4)
    perm_feats = torch.roll(eye_feats, shifts=1, dims=0)

    aligned_loss = loss_fn(eye_feats, eye_feats.clone())
    mismatched_loss = loss_fn(eye_feats, perm_feats)
    assert aligned_loss < mismatched_loss

    with pytest.raises(ValueError, match="shape"):
        loss_fn(torch.randn(4, 8), torch.randn(4, 16))
    with pytest.raises(ValueError, match="at least 2"):
        loss_fn(torch.randn(1, 8), torch.randn(1, 8))
    with pytest.raises(ValueError, match="temperature"):
        cl.SimCLR_Loss(batch_size=4, temperature=0.0)


@pytest.mark.parametrize("temperature", [0.1, 0.05, 0.5])
def test_contrastive_loss_embedding_single_temperature_and_no_nan(temperature):
    """ContrastiveLossEmbedding scales by 1/temperature once (not 1/temperature^2) and avoids NaN."""
    loss_fn = cl.ContrastiveLossEmbedding(temperature=temperature, device="cuda")
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)

    actual = loss_fn(embeddings)

    # Exact mathematical reference using logsumexp with single / temperature scaling
    sim = torch.matmul(embeddings, embeddings.t()) / temperature
    mask = torch.eye(embeddings.size(0), dtype=torch.bool)
    off_diag = sim[~mask].view(embeddings.size(0), -1)
    expected = -(torch.logsumexp(off_diag, dim=1) - torch.logsumexp(sim, dim=1)).mean()

    assert torch.isfinite(actual), f"Expected finite loss for tau={temperature}, got {actual}"
    assert torch.isclose(actual, expected, atol=1e-5)


def test_contrastive_loss_cross_entropy_follows_input_device():
    """ContrastiveLossCrossEntropy uses embeddings.device instead of hardcoded init device."""
    loss_fn = cl.ContrastiveLossCrossEntropy(temperature=0.5, device="cuda")
    embeddings = torch.randn(4, 8, requires_grad=True)
    labels = torch.arange(4)

    loss = loss_fn(embeddings, labels)
    assert loss.device == embeddings.device
    assert torch.isfinite(loss)
    loss.backward()
    assert embeddings.grad is not None


@pytest.mark.parametrize("neg_pairs", ["all", 2, 0.5])
def test_contrastive_loss_fn_valid_neg_pair_modes(neg_pairs):
    """contrastive_loss runs and propagates gradients for 'all', integer, and fractional neg_pairs."""
    torch.manual_seed(42)
    z1 = torch.randn(4, 8, requires_grad=True)
    z2 = torch.randn(4, 8, requires_grad=True)

    loss = cl.contrastive_loss(z1, z2, temperature=0.5, neg_pairs=neg_pairs)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
    assert z1.grad is not None and torch.isfinite(z1.grad).all()


def test_contrastive_loss_fn_rejects_batch_size_1_subsampling_and_invalid_args():
    """Subsampling negative pairs with batch_size=1 has 0 negative pairs and must raise ValueError."""
    z1 = torch.randn(1, 8)
    z2 = torch.randn(1, 8)

    with pytest.raises(ValueError, match="batch_size >= 2"):
        cl.contrastive_loss(z1, z2, temperature=0.5, neg_pairs=0.5)
    with pytest.raises(ValueError, match="temperature"):
        cl.contrastive_loss(torch.randn(3, 8), torch.randn(3, 8), temperature=-0.1)
    with pytest.raises(ValueError, match="Batch dimension"):
        cl.contrastive_loss(torch.randn(3, 8), torch.randn(2, 8))
    with pytest.raises(ValueError, match="neg_pairs"):
        cl.contrastive_loss(torch.randn(3, 8), torch.randn(3, 8), neg_pairs="invalid")
    with pytest.raises(ValueError, match="neg_pairs"):
        cl.contrastive_loss(torch.randn(3, 8), torch.randn(3, 8), neg_pairs=True)


@pytest.mark.parametrize("temperature", [0.01, 0.005])
def test_contrastive_loss_fn_low_temperature_no_nan(temperature):
    """contrastive_loss uses log-sum-exp stabilization and must not overflow to NaN at low temperature."""
    torch.manual_seed(0)
    z1 = torch.randn(4, 16, requires_grad=True)
    z2 = (z1.detach() + 0.05 * torch.randn(4, 16)).requires_grad_(True)

    loss = cl.contrastive_loss(z1, z2, temperature=temperature, neg_pairs="all")

    assert torch.isfinite(loss), f"Expected finite loss at tau={temperature}, got {loss}"
    loss.backward()
    assert z1.grad is not None and torch.isfinite(z1.grad).all()
    assert z2.grad is not None and torch.isfinite(z2.grad).all()


def test_contrastive_loss_fn_matches_exact_ntxent_at_standard_temperature():
    """logsumexp stabilization matches exact -log(num / den) formula at normal temperatures."""
    torch.manual_seed(7)
    z1 = torch.randn(4, 16)
    z2 = torch.randn(4, 16)
    tau = 0.5

    actual = cl.contrastive_loss(z1, z2, temperature=tau, neg_pairs="all")

    z = torch.cat([torch.nn.functional.normalize(z1, dim=1), torch.nn.functional.normalize(z2, dim=1)], dim=0)
    sim = torch.nn.functional.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2)
    pos = torch.roll(torch.eye(8), 4, 1)
    neg = torch.ones(8, 8) - torch.eye(8)
    expected = (-torch.log((torch.exp(sim / tau) * pos).sum(1) / (torch.exp(sim / tau) * neg).sum(1))).mean()
    assert torch.isclose(actual, expected, atol=1e-6)


def test_contrastive_losses_reject_non_2d_tensors():
    """All contrastive losses validate 2D [batch_size, feature_dim] inputs cleanly."""
    feat_3d = torch.randn(4, 2, 8)
    feat_1d = torch.randn(8)

    with pytest.raises(ValueError, match="2D"):
        cl.SimCLR_Loss(batch_size=4, temperature=0.5)(feat_3d, feat_3d)
    with pytest.raises(ValueError, match="2D"):
        cl.contrastive_loss(feat_3d, feat_3d)
    with pytest.raises(ValueError, match="2D"):
        cl.ContrastiveLossEmbedding(temperature=0.5, device="cpu")(feat_1d)
    with pytest.raises(ValueError, match="2D"):
        cl.ContrastiveLossCrossEntropy(temperature=0.5, device="cpu")(feat_3d, torch.arange(4))


def test_builtin_test_simclr_loss_runs_cleanly():
    """Built-in test_simclr_loss helper passes instead of raising AssertionError."""
    cl.test_simclr_loss()
