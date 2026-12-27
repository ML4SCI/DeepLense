import importlib
import os
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import matplotlib.pyplot as plt
import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODULE_NAMES = (
    "activation_funcs",
    "CBAM",
    "config",
    "dataloader",
    "model",
    "ranger",
    "train",
    "utils",
)


@contextmanager
def _scoped_subdir(rel_path: str):
    target_dir = str(PROJECT_ROOT / rel_path)
    saved_modules = {
        name: sys.modules.pop(name)
        for name in LOCAL_MODULE_NAMES
        if name in sys.modules
    }
    sys.path.insert(0, target_dir)
    try:
        yield
    finally:
        if sys.path and sys.path[0] == target_dir:
            sys.path.pop(0)
        for name in LOCAL_MODULE_NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        plt.close("all")


@pytest.mark.parametrize(
    ("model_name", "img_size"),
    [("Model_I", 150), ("Model_II", 64), ("Model_III", 64)],
)
def test_regression_fit_model_runs_and_saves_checkpoint(tmp_path, model_name, img_size):
    with _scoped_subdir(f"Regression/{model_name}"):
        model_mod = importlib.import_module("model")
        train_mod = importlib.import_module("train")
        utils_mod = importlib.import_module("utils")

        net = model_mod.Regressor().to(utils_mod.device)
        train_mod.EPOCHS = 2
        train_mod.SAVE_MODEL = True
        ckpt = tmp_path / f"{model_name}.pth"

        # Large target scales verify min_val_loss starts at inf rather than 999
        train_loader = [
            (torch.randn(2, 1, img_size, img_size), torch.full((2,), 50.0)),
            (torch.randn(2, 1, img_size, img_size), torch.full((2,), 50.0)),
        ]
        val_loader = [
            (torch.randn(2, 1, img_size, img_size), torch.full((2,), 50.0)),
        ]

        trained_model, loss_dict = train_mod.fit_model(
            net,
            checkpoint_path=str(ckpt),
            train_loader=train_loader,
            val_loader=val_loader,
        )

        assert trained_model is net
        assert len(loss_dict["train_loss"]) == 2
        assert len(loss_dict["val_loss"]) == 2
        assert ckpt.exists()


def test_regression_model_iii_plot_results_evaluates_passed_dataloader_not_test_loader():
    with _scoped_subdir("Regression/Model_III"):
        model_mod = importlib.import_module("model")
        train_mod = importlib.import_module("train")
        utils_mod = importlib.import_module("utils")

        net = model_mod.Regressor().to(utils_mod.device)
        criterion = nn.MSELoss()

        class ForbiddenLoader:
            def __len__(self):
                return 1

            def __iter__(self):
                raise AssertionError("plot_results must not touch test_loader")

        train_mod.test_loader = ForbiddenLoader()
        val_loader = [(torch.randn(2, 1, 64, 64), torch.randn(2))]

        train_mod.plot_results(net, val_loader, criterion, 0)


@pytest.mark.parametrize(
    ("model_name", "cls_name", "img_size"),
    [
        ("Model_I", "EffNetB2_backbone_model", 100),
        ("Model_II", "EffNetB1_backbone_model", 50),
        ("Model_III", "EffNetB1_backbone_model", 50),
    ],
)
def test_classification_fit_model_runs_across_all_models(model_name, cls_name, img_size):
    with _scoped_subdir(f"Classification/{model_name}"):
        model_mod = importlib.import_module("model")
        train_mod = importlib.import_module("train")
        utils_mod = importlib.import_module("utils")

        net = getattr(model_mod, cls_name)(pretrained=False).to(utils_mod.device)
        train_mod.EPOCHS = 2
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

        train_loader = [
            (torch.randn(2, 1, img_size, img_size), torch.tensor([0, 1])),
        ]
        val_loader = [
            (torch.randn(2, 1, img_size, img_size), torch.tensor([1, 2])),
        ]

        trained_model, loss_dict, acc_dict = train_mod.fit_model(
            net,
            criterion,
            optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
        )

        assert trained_model is net
        assert len(loss_dict["train_loss"]) == 2
        assert len(loss_dict["val_loss"]) == 2
        assert len(acc_dict["train_accuracy"]) == 2
        assert len(acc_dict["val_accuracy"]) == 2


@pytest.mark.parametrize(
    ("task", "model_name"),
    [
        ("Regression", "Model_I"),
        ("Regression", "Model_II"),
        ("Regression", "Model_III"),
        ("Classification", "Model_I"),
        ("Classification", "Model_II"),
        ("Classification", "Model_III"),
    ],
)
def test_empty_dataloader_and_missing_loaders_raise_value_error(task, model_name):
    with _scoped_subdir(f"{task}/{model_name}"):
        model_mod = importlib.import_module("model")
        train_mod = importlib.import_module("train")

        if task == "Regression":
            net = model_mod.Regressor()
            criterion = nn.MSELoss()
            optimizer = torch.optim.SGD(net.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=1e-3, epochs=1, steps_per_epoch=1
            )
            with pytest.raises(ValueError):
                train_mod.train_epoch(net, [], criterion, optimizer, scheduler, 0)
            with pytest.raises(ValueError):
                train_mod.test_epoch(net, [], criterion)
            with pytest.raises(ValueError):
                train_mod.fit_model(net, "unused.pth")
        else:
            cls = (
                getattr(model_mod, "EffNetB2_backbone_model", None)
                or getattr(model_mod, "EffNetB1_backbone_model")
            )
            net = cls(pretrained=False)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
            with pytest.raises(ValueError):
                train_mod.train_epoch(net, [], criterion, optimizer)
            with pytest.raises(ValueError):
                train_mod.val_epoch(net, [], criterion)
            with pytest.raises(ValueError):
                train_mod.fit_model(net, criterion, optimizer)
