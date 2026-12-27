"""physics_reconstruction_loss skips the physics terms whose weight is zero.

A disabled term used to be computed and then multiplied by 0. Since 0 * NaN is NaN,
a non-finite value inside a disabled term turned the whole objective into NaN, and its
branch stayed attached to the autograd graph. These tests pin the behaviour: a disabled
term cannot reach the loss, an enabled one still does.

``experiments/pretraining/train.py`` builds its datasets at import time from
``data/Model_I/{train,val}``, so the fixture imports it inside a temporary working
directory that holds two tiny ``.npy`` files per split. Nothing is trained.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PY = PROJECT_ROOT / "experiments" / "pretraining" / "train.py"
PHYSICS_WEIGHTS = (
    "POISSON_WEIGHT",
    "CURL_WEIGHT",
    "SMOOTH_PSI_WEIGHT",
    "SMOOTH_KAPPA_WEIGHT",
    "POS_KAPPA_WEIGHT",
)


def _write_fake_dataset(root: Path) -> None:
    for split in ("train", "val"):
        split_dir = root / "data" / "Model_I" / split
        split_dir.mkdir(parents=True)
        for index in range(2):
            np.save(split_dir / f"image_{index}.npy", np.zeros((1, 64, 64), dtype=np.float32))


@pytest.fixture(scope="module")
def train(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("physics_ssl")
    _write_fake_dataset(workdir)
    previous = Path.cwd()
    os.chdir(workdir)
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        spec = importlib.util.spec_from_file_location("physics_ssl_train", TRAIN_PY)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.chdir(previous)
    return module


class _StubModel:
    """Returns the six values physics_reconstruction_loss unpacks.

    The reconstructions are exact, so the two data terms are 0 and anything left in
    the loss comes from the physics terms under test.
    """

    def __init__(self, psi: torch.Tensor, kappa: torch.Tensor):
        self.psi = psi
        self.kappa = kappa

    def __call__(self, preprocessed: torch.Tensor):
        raw_recon = torch.zeros_like(preprocessed)
        return None, None, self.psi, self.kappa, preprocessed, raw_recon


def _batch(batch: int = 2, size: int = 8):
    preprocessed = torch.full((batch, 1, size, size), 0.5)
    raw = torch.zeros(batch, 1, size, size)
    return preprocessed, raw


def _disable_all_physics_terms(train, monkeypatch) -> None:
    for name in PHYSICS_WEIGHTS:
        monkeypatch.setattr(train, name, 0)


def test_non_finite_disabled_terms_do_not_poison_the_loss(train, monkeypatch):
    _disable_all_physics_terms(train, monkeypatch)

    psi = torch.full((2, 1, 8, 8), float("nan"), requires_grad=True)
    kappa = torch.full((2, 1, 8, 8), float("nan"), requires_grad=True)
    loss = train.physics_reconstruction_loss(_StubModel(psi, kappa), _batch())

    assert torch.isfinite(loss), "a disabled term still reached the loss"
    assert loss.item() == pytest.approx(0.0)


def test_disabled_terms_stay_out_of_the_autograd_graph(train, monkeypatch):
    _disable_all_physics_terms(train, monkeypatch)

    psi = torch.zeros(2, 1, 8, 8, requires_grad=True)
    kappa = torch.zeros(2, 1, 8, 8, requires_grad=True)
    loss = train.physics_reconstruction_loss(_StubModel(psi, kappa), _batch())

    # Nothing in the loss is connected to psi or kappa, so there is no graph to walk.
    assert not loss.requires_grad, "a disabled term kept the physics branch on the graph"
    assert psi.grad is None and kappa.grad is None


def test_enabled_term_still_contributes_exactly(train, monkeypatch):
    _disable_all_physics_terms(train, monkeypatch)
    monkeypatch.setattr(train, "POS_KAPPA_WEIGHT", 0.5)

    psi = torch.zeros(2, 1, 8, 8)
    kappa = torch.full((2, 1, 8, 8), -2.0)
    loss = train.physics_reconstruction_loss(_StubModel(psi, kappa), _batch())

    # F.relu(-kappa)**2 is 4.0 everywhere for kappa = -2.
    assert loss.item() == pytest.approx(0.5 * 4.0)


def test_enabled_term_with_non_finite_value_is_not_swallowed(train, monkeypatch):
    _disable_all_physics_terms(train, monkeypatch)
    monkeypatch.setattr(train, "POS_KAPPA_WEIGHT", 0.5)

    psi = torch.zeros(2, 1, 8, 8)
    kappa = torch.full((2, 1, 8, 8), float("nan"))
    loss = train.physics_reconstruction_loss(_StubModel(psi, kappa), _batch())

    assert not torch.isfinite(loss), "an enabled non-finite term must still surface"
