import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _SimSiamDummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))
        self.seen_train_modes = []

    def forward(self, x):
        self.seen_train_modes.append(self.training)
        return self.w * x, self.w * x


class _RegDummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 1)

    def forward(self, x):
        return self.lin(x).squeeze(-1)


class _ClsDummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 2)
        self.seen_train_modes = []
        self.seen_val_modes = []

    def forward(self, x):
        if self.training:
            self.seen_train_modes.append(True)
        else:
            self.seen_val_modes.append(False)
        return self.lin(x)


def test_simsiam_train_preserves_best_checkpoint_sets_train_mode_and_respects_schedule_flag(tmp_path):
    from utils.trainer.simsiam_train import simsiam_train

    model = _SimSiamDummy()
    model.eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    loader = [(torch.ones(2, 2), torch.ones(2, 2))]
    ckpt_path = tmp_path / "simsiam.pt"

    class _LossByEpoch(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, a, b):
            self.calls += 1
            # Epoch 0 (2 calls): loss=0.1 with zero grad so saved w == 1.0.
            if self.calls <= 2:
                return (a.sum() * 0.0) + 0.1
            # Epoch 1 (2 calls): loss=5.0 with nonzero grad so w changes away from 1.0.
            return 5.0 + 0.1 * a.sum()

    simsiam_train(
        epochs=2,
        model=model,
        device="cpu",
        train_loader=loader,
        criterion=_LossByEpoch(),
        optimizer=optimizer,
        use_lr_schedule=False,
        scheduler=None,
        path=str(ckpt_path),
    )

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert saved["w"].item() == 1.0
    assert len(model.seen_train_modes) == 4
    assert all(model.seen_train_modes)


def test_finetune_regression_selects_best_checkpoint_using_epoch_avg_val_loss(tmp_path, monkeypatch):
    from utils.trainer.finetune import finetune_regression

    reg = _RegDummy()
    with torch.no_grad():
        reg.lin.weight.zero_()
        reg.lin.bias.zero_()
    optimizer = torch.optim.SGD(reg.parameters(), lr=0.0)
    train_loader = [(torch.zeros(2, 2), torch.zeros(2))]

    class _TwoBatchEpochValLoader:
        def __init__(self):
            self.ep = 0

        def __len__(self):
            return 2

        def __iter__(self):
            self.ep += 1
            if self.ep == 1:
                # Batch losses: 100.0 and 0.01 -> mean = 50.005, last = 0.01
                return iter(
                    [
                        (torch.zeros(2, 2), torch.tensor([10.0, 10.0])),
                        (torch.zeros(2, 2), torch.tensor([0.1, 0.1])),
                    ]
                )
            # Batch losses: 1.0 and 0.25 -> mean = 0.625, last = 0.25
            return iter(
                [
                    (torch.zeros(2, 2), torch.tensor([1.0, 1.0])),
                    (torch.zeros(2, 2), torch.tensor([0.5, 0.5])),
                ]
            )

    save_calls = []
    orig_save = torch.save
    monkeypatch.setattr(torch, "save", lambda obj, p: save_calls.append(p) or orig_save(obj, p))

    ckpt = tmp_path / "reg.pt"
    finetune_regression(
        epochs=2,
        model=reg,
        device="cpu",
        train_loader=train_loader,
        criterion=nn.MSELoss(),
        optimizer=optimizer,
        saved_model_path=str(ckpt),
        valid_loader=_TwoBatchEpochValLoader(),
    )

    assert len(save_calls) == 2


def test_finetune_classification_saves_best_accuracy_checkpoint(tmp_path):
    from utils.trainer.finetune import finetune

    model = _ClsDummy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(4, 4)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    loader = [(x, y)]
    ckpt = tmp_path / "cls.pt"

    finetune(
        epochs=2,
        model=model,
        device="cpu",
        train_loader=loader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        saved_model_path=str(ckpt),
        valid_loader=loader,
    )
    assert ckpt.exists()


def test_train_contrastive_and_pair_track_epoch_loss_for_checkpointing(tmp_path):
    from utils.train import train_contrastive, train_contrastive_pair

    class _EmbNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1, 2))
            self.epoch_losses = [5.0, 0.2]

        def forward(self, x):
            return x * self.w

    # 1) train_contrastive: epoch 0 has loss ~5.4 -> updates w once;
    # epoch 1 updates w further and has loss ~0.3 < epoch 0, so best ckpt must equal epoch 1 w.
    net1 = _EmbNet()
    opt1 = torch.optim.SGD(net1.parameters(), lr=0.5)
    loader1 = [(torch.ones(2, 2), torch.zeros(2), torch.zeros(2))]

    class _SteppingLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, emb):
            self.calls += 1
            if self.calls == 1:
                return 5.0 + emb.sum() * 0.1
            return 0.2 + emb.sum() * 0.05

    ckpt1 = tmp_path / "contrastive.pt"
    train_contrastive(2, net1, "cpu", loader1, _SteppingLoss(), opt1, str(ckpt1))
    saved1 = torch.load(ckpt1, map_location="cpu", weights_only=True)
    assert torch.allclose(saved1["w"], net1.w)

    # 2) train_contrastive_pair: same check + ignores partial trailing batch of size != batch_size
    net2 = _EmbNet()
    opt2 = torch.optim.SGD(net2.parameters(), lr=0.5)
    loader2 = [
        (torch.ones(2, 2), torch.ones(2, 2), torch.zeros(2)),
        (torch.ones(1, 2), torch.ones(1, 2), torch.zeros(1)),
    ]

    class _PairSteppingLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, e1, e2):
            self.calls += 1
            if self.calls == 1:
                return 5.0 + e1.sum() * 0.1
            return 0.2 + e1.sum() * 0.05

    ckpt2 = tmp_path / "contrastive_pair.pt"
    train_contrastive_pair(2, net2, "cpu", loader2, _PairSteppingLoss(), opt2, str(ckpt2), batch_size=2)
    saved2 = torch.load(ckpt2, map_location="cpu", weights_only=True)
    assert torch.allclose(saved2["w"], net2.w)


def test_train_simplistic_restores_train_mode_each_epoch(tmp_path):
    from utils.train import train_simplistic

    model = _ClsDummy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    batch = (torch.randn(2, 4), torch.randn(2, 4), torch.tensor([0, 1], dtype=torch.long))
    loader = [batch]
    ckpt = tmp_path / "simplistic.pt"

    train_simplistic(
        epochs=2,
        model=model,
        device="cpu",
        train_loader=loader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        saved_model_path=str(ckpt),
        valid_loader=loader,
    )

    assert len(model.seen_train_modes) == 2
    assert len(model.seen_val_modes) == 2


def test_train_byol_sets_train_mode_and_compares_avg_loss(tmp_path):
    from utils.train import train_byol

    class _BYOLDummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))
            self.modes = []

        def forward(self, x0, x1):
            self.modes.append(self.training)
            return self.w * x0, self.w * x1

    model = _BYOLDummy()
    model.eval()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = [(torch.ones(2, 2), torch.ones(2, 2), torch.zeros(2))]

    class _DummyLoss(nn.Module):
        def forward(self, a, b):
            return (a + b).pow(2).mean()

    ckpt = tmp_path / "byol.pt"
    train_byol(2, model, "cpu", loader, _DummyLoss(), opt, str(ckpt), valid_loader=loader)
    assert model.modes == [True, True]
    assert ckpt.exists()
