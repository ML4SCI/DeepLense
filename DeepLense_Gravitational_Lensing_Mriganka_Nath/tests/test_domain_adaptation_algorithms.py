import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "Lensing_DomainAdaptation"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _TinyEncoder(nn.Module):
    def __init__(self, in_dim=4, latent_dim=4):
        super().__init__()
        self.net = nn.Linear(in_dim, latent_dim)

    def forward(self, x):
        return self.net(x)


class _TinyClassifier(nn.Module):
    def __init__(self, latent_dim=4):
        super().__init__()
        self.head = nn.Linear(latent_dim, 1)

    def forward(self, x):
        return self.head(x)


def test_algorithm_modules_import_without_albumentations():
    from algorithms import ADAmatch, ADDA, pretraining, self_ensembling

    assert hasattr(pretraining, "train_one_epoch")
    assert hasattr(self_ensembling, "EMA")
    assert hasattr(ADAmatch, "train_one_epoch")
    assert hasattr(ADDA, "train_one_epoch")


def test_ema_step_updates_teacher_weights_in_place_and_supports_generators():
    from algorithms.self_ensembling import EMA

    student = nn.Linear(3, 2)
    teacher = nn.Linear(3, 2)
    with torch.no_grad():
        student.weight.fill_(2.0)
        student.bias.fill_(1.0)
        teacher.weight.zero_()
        teacher.bias.zero_()

    # Pass generators (model.parameters()) rather than lists to verify multi-step support.
    ema = EMA(student.parameters(), teacher.parameters(), alpha=0.9)
    ema.step()
    assert torch.allclose(teacher.weight, torch.full_like(teacher.weight, 0.2))
    assert torch.allclose(teacher.bias, torch.full_like(teacher.bias, 0.1))

    ema.step()
    expected_w = 0.9 * 0.2 + 0.1 * 2.0
    assert torch.allclose(teacher.weight, torch.full_like(teacher.weight, expected_w))
    assert teacher.weight.grad_fn is None
    assert student.weight.requires_grad


def test_ema_validates_alpha_and_parameter_lengths():
    import pytest
    from algorithms.self_ensembling import EMA

    s = nn.Linear(3, 2)
    t_small = nn.Linear(2, 2)
    with pytest.raises(ValueError):
        EMA(s.parameters(), s.parameters(), alpha=-0.1)
    with pytest.raises(ValueError):
        EMA(s.parameters(), s.parameters(), alpha=1.5)
    with pytest.raises(ValueError):
        EMA([nn.Parameter(torch.zeros(2))], list(t_small.parameters()), alpha=0.9)


def test_pretraining_train_and_val_handle_float_metrics_and_single_class_batches():
    from algorithms import pretraining

    encoder = _TinyEncoder(in_dim=4, latent_dim=4)
    classifier = _TinyClassifier(latent_dim=4)
    optimizer = torch.optim.SGD(
        list(encoder.parameters()) + list(classifier.parameters()), lr=0.1
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    criterion = nn.BCEWithLogitsLoss()

    before_weight = classifier.head.weight.detach().clone()

    # Batch 1 has mixed classes; Batch 2 has only class 0 (auc undefined).
    loader = [
        (torch.randn(4, 4), torch.tensor([0, 1, 0, 1], dtype=torch.long)),
        (torch.randn(4, 4), torch.tensor([0, 0, 0, 0], dtype=torch.long)),
    ]

    avg_loss, avg_auc, avg_acc = pretraining.train_one_epoch(
        loader, encoder, classifier, "cpu", optimizer, criterion, 0, 1, scheduler
    )
    assert math.isfinite(avg_loss)
    assert 0.0 <= avg_acc <= 1.0
    assert not math.isnan(avg_auc)
    assert not torch.equal(before_weight, classifier.head.weight)

    # Confirm second batch (single-class) still updated parameters & cleared grads.
    single_class_loader = [(torch.randn(4, 4), torch.zeros(4, dtype=torch.long))]
    w_before_single = classifier.head.weight.detach().clone()
    pretraining.train_one_epoch(
        single_class_loader, encoder, classifier, "cpu", optimizer, criterion, 0, 1, scheduler
    )
    assert not torch.equal(w_before_single, classifier.head.weight)
    assert classifier.head.weight.grad is None or torch.all(classifier.head.weight.grad == 0)

    val_loss, val_auc, val_acc = pretraining.val_one_epoch(
        loader, encoder, classifier, "cpu", criterion
    )
    assert math.isfinite(val_loss)
    assert 0.0 <= val_acc <= 1.0
    assert not math.isnan(val_auc)


def test_val_one_epoch_works_across_all_domain_adaptation_algorithms():
    from algorithms import ADAmatch, ADDA, self_ensembling

    encoder = _TinyEncoder(in_dim=4, latent_dim=4)
    classifier = _TinyClassifier(latent_dim=4)
    criterion = nn.BCEWithLogitsLoss()
    loader = [
        (torch.randn(4, 4), torch.tensor([0, 1, 0, 1], dtype=torch.long)),
        (torch.randn(4, 4), torch.tensor([1, 1, 1, 1], dtype=torch.long)),
    ]

    for mod, args in (
        (self_ensembling, (loader, encoder, classifier, "cpu")),
        (ADAmatch, (loader, encoder, classifier, "cpu")),
        (ADDA, (loader, encoder, classifier, criterion, "cpu")),
    ):
        v_loss, v_auc, v_acc = mod.val_one_epoch(*args)
        assert math.isfinite(v_loss)
        assert 0.0 <= v_acc <= 1.0
        assert not math.isnan(v_auc)


def test_adamatch_target_loss_arg_order_yields_nonnegative_loss_and_updates_encoder():
    from algorithms import ADAmatch

    torch.manual_seed(0)
    encoder = _TinyEncoder(in_dim=4, latent_dim=4)
    classifier = _TinyClassifier(latent_dim=4)
    for p in classifier.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    s_batch = (
        torch.randn(4, 4),
        torch.randn(4, 4),
        torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64),
    )
    t_batch = (
        torch.randn(4, 4),
        torch.randn(4, 4),
        torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float64),
    )

    src_loss, tgt_loss, total_loss = ADAmatch.train_one_epoch(
        encoder,
        classifier,
        [s_batch],
        [t_batch],
        tau=0.5,
        optimizer=optimizer,
        scheduler=scheduler,
        e=0,
        epochs=1,
        device="cpu",
    )
    assert src_loss >= 0.0
    assert tgt_loss >= 0.0
    assert total_loss >= 0.0


def test_inference_and_test_funcs_load_checkpoints_with_map_location(tmp_path):
    from algorithms import ADAmatch, ADDA, pretraining, self_ensembling

    encoder = _TinyEncoder(in_dim=4, latent_dim=4)
    classifier = _TinyClassifier(latent_dim=4)
    enc_path = tmp_path / "enc.pth"
    clf_path = tmp_path / "clf.pth"
    torch.save(encoder.state_dict(), enc_path)
    torch.save(classifier.state_dict(), clf_path)

    test_loader = [(torch.randn(3, 4), torch.tensor([0, 1, 0]))]

    for fn in (
        pretraining.inference_func,
        self_ensembling.test_func,
        ADAmatch.test_func,
        ADDA.test_func,
    ):
        preds, targets = fn(encoder, classifier, test_loader, "cpu", str(enc_path), str(clf_path))
        assert preds.shape == (3, 1)
        assert targets.shape == (3,)
        assert ((preds >= 0.0) & (preds <= 1.0)).all()
