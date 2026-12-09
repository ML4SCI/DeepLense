"""Helpers for the grid-based super-resolution training loop."""

from collections.abc import Callable, Iterable
from typing import TypeVar

import torch

Batch = TypeVar("Batch")


def collect_validation_losses(
    model: torch.nn.Module,
    batches: Iterable[Batch],
    loss_for_batch: Callable[[Batch], torch.Tensor],
) -> list[float]:
    """Evaluate batches without updating training state or building autograd graphs."""
    was_training = model.training
    model.eval()
    losses = []
    try:
        with torch.no_grad():
            for batch in batches:
                losses.append(float(loss_for_batch(batch).detach().item()))
    finally:
        model.train(was_training)
    return losses
