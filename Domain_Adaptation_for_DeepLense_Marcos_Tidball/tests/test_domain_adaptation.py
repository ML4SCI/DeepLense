"""Regression tests for Domain_Adaptation_for_DeepLense_Marcos_Tidball."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from deeplense_domain_adaptation.algorithms.adamatch import Adamatch
from deeplense_domain_adaptation.algorithms.adda import Adda
from deeplense_domain_adaptation.algorithms.self_ensemble import SelfEnsemble
from deeplense_domain_adaptation.algorithms.supervised import Supervised
from deeplense_domain_adaptation.data.dataset import NumpyDataset, get_dataloader


class TinyEncoder(nn.Module):
    def __init__(self, in_ch=1, feat_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(4, feat_dim),
        )

    def forward(self, x):
        return self.net(x)


class TinyClassifier(nn.Module):
    def __init__(self, feat_dim=8, num_classes=3):
        super().__init__()
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


class ZeroClassClassifier(nn.Module):
    """Deterministic classifier that always predicts wrong class for class-1 labels."""

    def __init__(self, feat_dim=8, num_classes=3, forced_class=2):
        super().__init__()
        self.bias_param = nn.Parameter(torch.zeros(1))
        self.num_classes = num_classes
        self.forced_class = forced_class

    def forward(self, x):
        logits = torch.full((x.size(0), self.num_classes), -10.0, device=x.device)
        logits[:, self.forced_class] = 10.0
        return logits + 0.0 * self.bias_param


def _make_loader(num_samples, batch_size, fixed_label=0, shuffle=False):
    x = torch.randn(num_samples, 1, 16, 16)
    y = torch.full((num_samples,), fixed_label, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def test_numpy_dataset_documented_2d_labels_and_none_transform(tmp_path):
    """NumpyDataset handles documented [N, 1] label arrays and transform=None cleanly."""
    imgs = np.random.rand(6, 1, 16, 16).astype(np.float32)
    labels = np.array([[0], [1], [2], [0], [1], [2]], dtype=np.int64)
    imgs_path = tmp_path / "imgs.npy"
    labels_path = tmp_path / "labels.npy"
    np.save(imgs_path, imgs)
    np.save(labels_path, labels)

    ds = NumpyDataset(str(imgs_path), str(labels_path), transform=None)
    sample_x, sample_y = ds[0]
    assert sample_x.shape == (1, 16, 16)
    assert sample_x.dtype == torch.float32
    assert sample_y.ndim == 0

    loader = get_dataloader(
        str(imgs_path), str(labels_path), augmentations=None, bs=3, num_workers=0
    )
    batch_x, batch_y = next(iter(loader))
    assert batch_x.shape == (3, 1, 16, 16)
    assert batch_y.shape == (3,)
    loss = nn.CrossEntropyLoss()(torch.randn(3, 3), batch_y)
    assert torch.isfinite(loss)


def test_numpy_dataset_rejects_mismatched_lengths(tmp_path):
    imgs_path = tmp_path / "imgs.npy"
    labels_path = tmp_path / "labels.npy"
    np.save(imgs_path, np.zeros((5, 1, 8, 8), dtype=np.float32))
    np.save(labels_path, np.zeros((3, 1), dtype=np.int64))

    with pytest.raises(ValueError, match="Length mismatch"):
        NumpyDataset(str(imgs_path), str(labels_path), transform=None)


def test_supervised_saves_checkpoint_even_at_zero_validation_accuracy(tmp_path):
    """Supervised.train must not raise FileNotFoundError when validation accuracy stays 0.0."""
    torch.manual_seed(0)
    enc = TinyEncoder()
    # Target test labels are all class 1, classifier always predicts class 2 -> 0% accuracy
    clf = ZeroClassClassifier(forced_class=2)
    algo = Supervised(enc, clf)

    train_loader = _make_loader(6, batch_size=2, fixed_label=0)
    val_loader = _make_loader(4, batch_size=2, fixed_label=1)
    save_path = tmp_path / "supervised.pt"
    hparams = {"learning_rate": 1e-3, "weight_decay": 0.0, "cyclic_scheduler": True}

    out_enc, out_clf = algo.train(train_loader, val_loader, epochs=2, hyperparams=hparams, save_path=str(save_path))
    assert save_path.exists()
    assert out_enc is enc and out_clf is clf


def test_adamatch_unbalanced_loaders_loss_denominator_and_per_class_alignment(tmp_path, monkeypatch):
    """AdaMatch averages over actual zipped steps and aligns per-class expectations (dim=0)."""
    torch.manual_seed(1)
    enc = TinyEncoder()
    clf = ZeroClassClassifier(forced_class=2)
    algo = Adamatch(enc, clf)

    # 4 source batches (len=4) vs 2 target batches (len=2) -> zip executes 2 batches/epoch
    src_w = _make_loader(8, batch_size=2, fixed_label=0)
    src_s = _make_loader(8, batch_size=2, fixed_label=0)
    tgt_w = _make_loader(4, batch_size=2, fixed_label=1)
    tgt_s = _make_loader(4, batch_size=2, fixed_label=1)
    tgt_test = _make_loader(4, batch_size=2, fixed_label=1)

    recorded_norm_inputs = []
    orig_normalize = torch.nn.functional.normalize

    def spy_normalize(input, *args, **kwargs):
        recorded_norm_inputs.append(input.detach().clone())
        return orig_normalize(input, *args, **kwargs)

    # Capture what target softmax is multiplied by when computing final_pseudolabels
    recorded_src_loss = []
    orig_src_loss = algo._compute_source_loss

    def spy_src_loss(lw, ls, labels):
        val = orig_src_loss(lw, ls, labels)
        recorded_src_loss.append(val.item())
        return val

    monkeypatch.setattr(torch.nn.functional, "normalize", spy_normalize)
    monkeypatch.setattr(algo, "_compute_source_loss", spy_src_loss)

    hparams = {"learning_rate": 1e-3, "weight_decay": 0.0, "cyclic_scheduler": True, "tau": 0.9}
    save_path = tmp_path / "adamatch.pt"
    algo.train(src_w, src_s, tgt_w, tgt_s, tgt_test, epochs=2, hyperparams=hparams, save_path=str(save_path))

    # Epoch 1 loss must equal average of the 2 actual zipped steps (not sum / max=4)
    # With ZeroClassClassifier predicting class 2 and labels 0, source_loss ~= 20.0, target_loss == 0.0
    assert algo.history["epoch_loss"][0] == pytest.approx(sum(recorded_src_loss[:2]) / 2, rel=1e-4)
    # Verify per-class expectation_ratio was NOT degenerate 1.0 when source predicts class 2 -> actually skew test:
    # Let's check expectation_ratio directly with non-uniform source vs target distributions below too.


def test_adamatch_expectation_ratio_differs_across_skewed_classes(tmp_path, monkeypatch):
    """Per-class alignment in AdaMatch scales each class independently rather than multiplying by 1.0."""
    src_w = _make_loader(2, batch_size=2, fixed_label=0)
    src_s = _make_loader(2, batch_size=2, fixed_label=0)
    tgt_w = _make_loader(2, batch_size=2, fixed_label=1)
    tgt_s = _make_loader(2, batch_size=2, fixed_label=1)
    tgt_test = _make_loader(2, batch_size=2, fixed_label=1)

    class SkewedClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            # First call on combined batch: first 4 rows are source (prefer class 0), last 4 rows are target (prefer class 2)
            half = x.size(0) // 2
            logits = torch.zeros(x.size(0), 3, device=x.device)
            if x.size(0) == 8:
                logits[:half, 0] = 4.0
                logits[half:, 2] = 4.0
            else:
                logits[:, 0] = 4.0
            return logits + 0.0 * self.p

    algo = Adamatch(TinyEncoder(), SkewedClassifier())
    captured = []
    orig_norm = torch.nn.functional.normalize

    def spy_norm(tensor, *args, **kwargs):
        captured.append(tensor.detach().clone())
        return orig_norm(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "normalize", spy_norm)
    hparams = {"learning_rate": 1e-3, "weight_decay": 0.0, "cyclic_scheduler": False, "tau": 0.9}
    algo.train(src_w, src_s, tgt_w, tgt_s, tgt_test, epochs=1, hyperparams=hparams, save_path=str(tmp_path / "am.pt"))

    # Under dim=0 expectation alignment, source favors class 0 while target favors class 2,
    # so scaled class 0 probability is boosted relative to class 2 (ratio col0 > ratio col2).
    scaled = captured[0]
    assert (scaled[:, 0] > scaled[:, 2]).all(), f"Expected class 0 boosted over class 2, got {scaled}"


def test_adda_handles_unbalanced_loaders_scheduler_and_zero_acc(tmp_path):
    """Adda completes OneCycleLR and saves checkpoints when source/target loaders differ in length."""
    torch.manual_seed(2)
    src_enc = TinyEncoder()
    tgt_enc = TinyEncoder()
    clf = ZeroClassClassifier(forced_class=2)
    disc = nn.Linear(8, 2)
    algo = Adda(src_enc, tgt_enc, clf, disc)

    # len(source)=4 batches, len(target)=2 batches -> zip runs 2 steps/epoch
    src_loader = _make_loader(8, batch_size=2, fixed_label=0)
    tgt_loader = _make_loader(4, batch_size=2, fixed_label=1)
    tgt_test = _make_loader(4, batch_size=2, fixed_label=1)

    hparams = {
        "learning_rate_target": 1e-4,
        "learning_rate_discriminator": 1e-4,
        "weight_decay": 0.0,
        "cyclic_scheduler": True,
    }
    save_path = tmp_path / "adda.pt"
    out_enc, out_clf = algo.train(src_loader, tgt_loader, tgt_test, epochs=2, hyperparams=hparams, save_path=str(save_path))
    assert save_path.exists()
    assert len(algo.history["loss_discriminator"]) == 2
    assert np.isfinite(algo.history["loss_discriminator"]).all()


def test_self_ensemble_ema_no_grad_and_unbalanced_loaders(tmp_path):
    """SelfEnsemble handles unbalanced loaders, zero accuracy, and EMA updates cleanly."""
    torch.manual_seed(3)
    s_enc, t_enc = TinyEncoder(), TinyEncoder()
    s_clf = ZeroClassClassifier(forced_class=2)
    t_clf = ZeroClassClassifier(forced_class=2)
    algo = SelfEnsemble(s_enc, s_clf, t_enc, t_clf)

    # Explicitly test _EMA.step safely works without autograd graph even if teacher param has requires_grad=True
    p_student = nn.Parameter(torch.ones(2, 2))
    p_teacher = nn.Parameter(torch.zeros(2, 2))
    ema = SelfEnsemble._EMA([p_student], [p_teacher], alpha=0.5)
    ema.step()
    assert torch.allclose(p_teacher, torch.full((2, 2), 0.5))

    src_loader = _make_loader(8, batch_size=2, fixed_label=0)
    tgt_loader = _make_loader(4, batch_size=2, fixed_label=1)
    tgt_test = _make_loader(4, batch_size=2, fixed_label=1)
    hparams = {
        "learning_rate": 1e-3,
        "unsupervised_weight": 1.0,
        "weight_decay": 0.0,
        "cyclic_scheduler": True,
    }
    save_path = tmp_path / "se.pt"
    algo.train(src_loader, tgt_loader, tgt_test, epochs=2, hyperparams=hparams, save_path=str(save_path))
    assert save_path.exists()
    assert len(algo.history["supervised_loss"]) == 2
